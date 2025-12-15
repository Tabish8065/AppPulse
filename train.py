
# train.py (refactored — alphabetical features enforced, HPO-ready)
import os, sys, json, glob, time, argparse, random
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import logging

# -------------------------
# Logging
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("train")

# -------------------------
# Hyperparameters (CLI + sensible defaults)
# -------------------------
def load_hparams():
    parser = argparse.ArgumentParser()
    parser.add_argument("--SEQ_LEN",       type=int,   default=int(os.environ.get("SEQ_LEN", "90")))
    parser.add_argument("--BATCH_SIZE",    type=int,   default=int(os.environ.get("BATCH_SIZE", "64")))
    parser.add_argument("--EPOCHS",        type=int,   default=int(os.environ.get("EPOCHS", "25")))
    parser.add_argument("--LR",            type=float, default=float(os.environ.get("LR", "1e-3")))
    parser.add_argument("--PATIENCE",      type=int,   default=int(os.environ.get("PATIENCE", "5")))
    parser.add_argument("--WINDOW_STRIDE", type=int,   default=int(os.environ.get("WINDOW_STRIDE", "30")))
    parser.add_argument("--VAL_FRACTION",  type=float, default=float(os.environ.get("VAL_FRACTION", "0.1")))
    parser.add_argument("--SEED",          type=int,   default=int(os.environ.get("SEED", "42")))
    parser.add_argument("--NORM_MODE",     type=str,   default=os.environ.get("NORM_MODE", "global"))
    return parser.parse_args()

HP = load_hparams()
SEQ_LEN        = int(HP.SEQ_LEN)
BATCH_SIZE     = int(HP.BATCH_SIZE)
EPOCHS         = int(HP.EPOCHS)
LR             = float(HP.LR)
PATIENCE       = int(HP.PATIENCE)
WINDOW_STRIDE  = int(HP.WINDOW_STRIDE)
VAL_FRACTION   = float(HP.VAL_FRACTION)
SEED           = int(HP.SEED)
NORM_MODE      = str(HP.NORM_MODE).lower()

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

MODEL_DIR = os.environ.get("SM_MODEL_DIR", "./model")          # where artifacts are saved
INPUT_DIR = os.environ.get("SM_CHANNEL_TRAIN", "./dataset") # training CSV path/channel

# -------------------------
# Model
# -------------------------
class LSTMAE(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, num_layers: int = 2):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, num_layers=num_layers, batch_first=True)
        self.fc      = nn.Linear(hidden, hidden)   # bottleneck
        self.decoder = nn.LSTM(hidden, hidden, num_layers=num_layers, batch_first=True)
        self.head    = nn.Linear(hidden, n_features)

    def forward(self, x):
        enc_out, _ = self.encoder(x)           # [B, T, H]
        z = self.fc(enc_out[:, -1, :])         # [B, H]
        dec_in = z.unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(dec_in)
        y = self.head(dec_out)                 # [B, T, F]
        return y

# -------------------------
# Data utilities
# -------------------------
def _normalize_header(name: str) -> str:
    if not isinstance(name, str):
        return name
    return " ".join(name.strip().split())

def load_all_csv_intersection(path: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load all CSVs, compute the intersection of numeric columns across files,
    and RETURN FEATURES IN **ALPHABETICAL ORDER**. Reorders every frame to that order.
    """
    files = glob.glob(os.path.join(path, "*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under: {path}")

    frames, sets = [], []
    for f in files:
        d = pd.read_csv(f)
        d = d.loc[:, ~d.columns.duplicated(keep="first")]
        d.columns = [_normalize_header(c) for c in d.columns]

        # host
        if "host" not in d.columns:
            d["host"] = os.path.splitext(os.path.basename(f))[0]

        # timestamp
        if "timestamp" in d.columns:
            d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
            d = d.dropna(subset=["timestamp"])
        else:
            # fallback monotonic timestamps
            d["timestamp"] = pd.to_datetime(np.arange(len(d)), unit="s")

        # numeric features excluding meta
        num_cols = d.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c not in ("timestamp", "host")]
        sets.append(set(num_cols))
        frames.append(d)

    # Intersection + alphabetical order (SOURCE OF TRUTH)
    common = sorted(list(set.intersection(*sets)))
    if not common:
        raise ValueError("No common numeric feature columns across CSVs.")

    # Reorder every frame to alphabetical feature order (and meta first)
    ordered_cols = ["timestamp", "host"] + common
    df = pd.concat(frames, ignore_index=True)
    df = df[ordered_cols].sort_values("timestamp")

    # Pre-flight order check (will reorder if someone changed the header later)
    header_no_meta = [c for c in df.columns if c not in ("timestamp", "host")]
    if header_no_meta != common:
        log.warning("[Order] Detected header order mismatch; enforcing alphabetical order.")
        df = df[ordered_cols]

    log.info(f"[Data] Files={len(files)} Rows={len(df)} Features({len(common)}): {common}")
    return df, common

def time_based_train_val_split(df: pd.DataFrame, val_fraction: float):
    tr_parts, va_parts = [], []
    for host, g in df.groupby("host"):
        g = g.sort_values("timestamp")
        n = len(g)
        split = max(1, int((1.0 - val_fraction) * n))
        tr_parts.append(g.iloc[:split])
        va_parts.append(g.iloc[split:])
    df_tr = pd.concat(tr_parts, ignore_index=True)
    df_va = pd.concat(va_parts, ignore_index=True)
    log.info(f"[Split] Train_rows={len(df_tr)} Val_rows={len(df_va)}")
    return df_tr, df_va

def compute_norm_stats_global(df_train: pd.DataFrame, features: List[str]) -> Dict:
    """
    GLOBAL (mean/std) from TRAIN rows only — matches serving expectation.
    """
    vals = df_train[features].values.astype(np.float32)
    mu = vals.mean(axis=0); sigma = vals.std(axis=0) + 1e-6
    stats = {"GLOBAL": {"mu": mu.tolist(), "sigma": sigma.tolist()}}
    return {"per_host": False, "stats": stats}

def build_host_arrays(df: pd.DataFrame, features: List[str], norm_stats: Dict) -> Dict[str, np.ndarray]:
    mu = np.asarray(norm_stats["stats"]["GLOBAL"]["mu"], dtype=np.float32)
    sigma = np.asarray(norm_stats["stats"]["GLOBAL"]["sigma"], dtype=np.float32)
    host_arrays = {}
    for host, g in df.groupby("host"):
        vals = g[features].values.astype(np.float32)
        vals = (vals - mu) / sigma
        vals = np.clip(vals, -5.0, 5.0)
        host_arrays[host] = vals  # [N_rows, F]
    return host_arrays

class WindowDataset(Dataset):
    """
    Yields sliding windows (seq_len) with given stride from normalized per-host arrays.
    No giant [N,T,F] materialization; windows are collected lazily.
    """
    def __init__(self, host_arrays: Dict[str, np.ndarray], seq_len: int, stride: int):
        self.host_arrays = host_arrays
        self.seq_len = int(seq_len)
        self.stride = max(1, int(stride))
        self.index = []  # list of (host, start_idx)
        total_rows = 0
        for host, arr in host_arrays.items():
            n = arr.shape[0]
            total_rows += n
            n_w = max(0, (n - self.seq_len) // self.stride + 1)
            for k in range(n_w):
                self.index.append((host, k * self.stride))
        log.info(f"[Dataset] Total_rows={total_rows} Total_windows={len(self.index)} "
                 f"(seq_len={self.seq_len}, stride={self.stride})")

    def __len__(self): return len(self.index)

    def __getitem__(self, i: int):
        host, start = self.index[i]
        arr = self.host_arrays[host]
        x = arr[start:start + self.seq_len]  # [T, F]
        return x.astype(np.float32)

# -------------------------
# Training
# -------------------------
def train():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1) Load all CSVs and enforce ALPHABETICAL feature order
    df, features = load_all_csv_intersection(INPUT_DIR)          # <- alphabetical list guaranteed
    log.info(f"[Order] Final alphabetical features: {features}")

    # 2) Per-host time-based split
    df_tr, df_va = time_based_train_val_split(df, VAL_FRACTION)

    # 3) GLOBAL normalization stats from TRAIN rows only
    norm_stats = compute_norm_stats_global(df_tr, features)

    # 4) Build normalized per-host arrays
    host_arrays_tr  = build_host_arrays(df_tr, features, norm_stats)
    host_arrays_val = build_host_arrays(df_va, features, norm_stats)

    # 5) Datasets & Loaders
    ds_train = WindowDataset(host_arrays_tr,  seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
    ds_val   = WindowDataset(host_arrays_val, seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
    if len(ds_train) < BATCH_SIZE or len(ds_val) == 0:
        raise ValueError("Insufficient windows; adjust SEQ_LEN/BATCH_SIZE or increase data.")

    suggested_workers = max(0, (os.cpu_count() or 4) - 1)
    num_workers_tr = min(4, suggested_workers)
    num_workers_va = min(2, suggested_workers)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        ds_train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
        num_workers=num_workers_tr, persistent_workers=True if num_workers_tr > 0 else False,
        pin_memory=pin
    )
    val_loader = DataLoader(
        ds_val,   batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
        num_workers=num_workers_va, persistent_workers=True if num_workers_va > 0 else False,
        pin_memory=pin
    )

    # 6) Model, Optimizer, Loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMAE(n_features=len(features))
    # Optional compile for speed if supported
    try:
        model = torch.compile(model)
        log.info("[Perf] torch.compile enabled.")
    except Exception as e:
        log.info(f"[Perf] torch.compile skipped: {e}")
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    log.info(f"[HP] SEQ_LEN={SEQ_LEN} BATCH_SIZE={BATCH_SIZE} EPOCHS={EPOCHS} "
             f"LR={LR} PATIENCE={PATIENCE} WINDOW_STRIDE={WINDOW_STRIDE} VAL_FRACTION={VAL_FRACTION}")
    log.info(f"[Norm] Mode={NORM_MODE} (GLOBAL)")

    # 7) Training loop with early stopping
    best_val = float("inf"); best_state = None; patience_left = PATIENCE
    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        total_tr = 0.0; n_tr = 0
        for x in train_loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            y = model(x)
            loss = loss_fn(y, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total_tr += loss.item() * x.size(0); n_tr += x.size(0)
        tr_loss = total_tr / max(1, n_tr)

        model.eval()
        total_va = 0.0; n_va = 0
        with torch.no_grad():
            for x in val_loader:
                x = x.to(device, non_blocking=True)
                y = model(x)
                loss = loss_fn(y, x)
                total_va += loss.item() * x.size(0); n_va += x.size(0)
        va_loss = total_va / max(1, n_va)
        dt = time.perf_counter() - t0
        log.info(f"[Train] Epoch {epoch}/{EPOCHS} time={dt:.1f}s train={tr_loss:.6f} val={va_loss:.6f}")

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
            log.info(f"[ES] New best val={best_val:.6f}")
        else:
            patience_left -= 1
            log.info(f"[ES] Patience left={patience_left}")
            if patience_left <= 0:
                log.info("[ES] Early stopping.")
                break

    # 8) Final eval & save artifacts
    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "model.pt"))

    # Save alphabetical features.json (SOURCE OF TRUTH for inference order)
    with open(os.path.join(MODEL_DIR, "features.json"), "w") as f:
        json.dump({"features": features, "seq_len": SEQ_LEN, "norm_mode": "global"}, f)

    # Save normalization stats
    with open(os.path.join(MODEL_DIR, "norm_stats.json"), "w") as f:
        json.dump(norm_stats, f)

    # --- Calibration for health mapping in inference ---
    errs = []
    model.eval()
    with torch.no_grad():
        for x in val_loader:
            x = x.to(device, non_blocking=True)
            y = model(x)
            err = (y - x).pow(2).mean(dim=(1,2))  # per-window total error
            errs.extend(err.detach().cpu().numpy().tolist())
    mu_e = float(np.mean(errs)); sigma_e = float(np.std(errs) + 1e-8)
    with open(os.path.join(MODEL_DIR, "calibration.json"), "w") as f:
        json.dump({"err_mu": mu_e, "err_sigma": sigma_e, "alpha": 1.0}, f)

    # Single-line metric print for SageMaker HPO (Regex: r"val_mse=([0-9\\.]+)")
    print(f"val_mse={best_val:.6f}")

    log.info(f"[Done] Artifacts saved to {MODEL_DIR} "
             f"(model.pt, features.json [alphabetical], norm_stats.json, calibration.json)")

if __name__ == "__main__":
    train()
