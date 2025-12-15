
# inference.py (drop-in)
import os, json, numpy as np, torch
from torch import nn

# -------------------------
# Model
# -------------------------
class LSTMAE(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, num_layers: int = 2):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden, hidden)
        self.decoder = nn.LSTM(hidden, hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden, n_features)

    def forward(self, x):
        enc_out, _ = self.encoder(x)           # [B, T, H]
        z = self.fc(enc_out[:, -1, :])         # [B, H]
        dec_in = z.unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(dec_in)
        y = self.head(dec_out)                 # [B, T, F]
        return y

# -------------------------
# SageMaker/TorchServe hooks
# -------------------------

def model_fn(model_dir):
    # Load metadata
    with open(os.path.join(model_dir, "features.json")) as f:
        meta = json.load(f)
    with open(os.path.join(model_dir, "norm_stats.json")) as f:
        norm = json.load(f)

    # Optional calibration
    cal_path = os.path.join(model_dir, "calibration.json")
    calibration = None
    if os.path.exists(cal_path):
        with open(cal_path) as f:
            calibration = json.load(f)

    # Build model
    model = LSTMAE(n_features=len(meta["features"]))
    state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")

    # --------- FIX: handle PyTorch 2 torch.compile checkpoints ----------
    if isinstance(state, dict):
        # If key mismatch with _orig_mod., strip the prefix
        if any(k.startswith("_orig_mod.") for k in state.keys()):
            state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    # -------------------------------------------------------------------

    model.load_state_dict(state, strict=True)  # strict=True so we catch real mismatches
    model.eval()

    # Attach for predict_fn
    model.meta = meta
    model.norm = norm
    model.calibration = calibration
    return model


def input_fn(request_body, content_type="application/json"):
    payload = json.loads(request_body)
    series = np.asarray(payload["series"], dtype=np.float32)   # [T, F]
    host = payload.get("host", "GLOBAL")
    return {"series": series, "host": host}

def _apply_normalization(series, host, model):
    stats = model.norm["stats"]
    # GLOBAL only (as saved)
    st = stats["GLOBAL"]
    mu = np.asarray(st["mu"], dtype=np.float32)
    sigma = np.asarray(st["sigma"], dtype=np.float32)
    return (series - mu) / sigma

def predict_fn(input_data, model):
    series = input_data["series"]   # [T, F]
    host = input_data["host"]

    # Strict checks
    seq_len_expected = int(model.meta["seq_len"])
    if series.shape[0] != seq_len_expected:
        raise ValueError(f"Bad seq_len: expected {seq_len_expected}, got {series.shape[0]}")
    if series.shape[1] != len(model.meta["features"]):
        raise ValueError(f"Bad n_features: expected {len(model.meta['features'])}, got {series.shape[1]}")

    # Normalize
    series_norm = _apply_normalization(series, host, model)

    x = torch.tensor(series_norm).unsqueeze(0)  # [1, T, F]
    with torch.no_grad():
        recon = model(x)                        # [1, T, F]
        err = (recon - x).pow(2)               # [1, T, F]

    # Per-feature and total error
    per_feat_err = err.mean(dim=1).squeeze(0).numpy().astype(np.float32)   # [F]
    total_err = float(per_feat_err.mean())

    # Health mapping (calibrated if available)
    cal = getattr(model, "calibration", None)
    if cal:
        mu_e = float(cal.get("err_mu", 0.0))
        sigma_e = float(cal.get("err_sigma", 1.0))
        alpha = float(cal.get("alpha", 1.0))
        z = (total_err - mu_e) / (sigma_e + 1e-8)
        health = float(1.0 / (1.0 + np.exp(alpha * z)))
    else:
        eps = 1e-8
        norm_err = total_err / (total_err + 1.0 + eps)
        health = float(1.0 - norm_err)

    # Top-3 features by error
    feats = model.meta["features"]
    pairs = sorted(zip(feats, per_feat_err), key=lambda x: x[1], reverse=True)
    top3 = [{"feature": k, "error": float(v)} for k, v in pairs[:3]]

    # Tail health sparkline & ETA (last K steps)
    step_err = err.mean(dim=2).squeeze(0).numpy().astype(np.float32)          # [T]
    step_health = 1.0 - (step_err / (step_err + 1.0 + 1e-8))
    K = min(20, step_health.shape[0])
    y = step_health[-K:]
    x_idx = np.arange(K, dtype=np.float32)
    th = 0.7
    eta = float("inf")
    try:
        a, b = np.polyfit(x_idx, y, 1)
        if a < 0:
            x_hit = (th - b) / a
            future_steps = max(0.0, x_hit - (K - 1))
            eta = future_steps * 0.5  # minutes (each step ~30s)
    except Exception:
        eta = float("inf")

    return {
        "host": host,
        "health_score": health,
        "eta_minutes_to_threshold": eta,
        "top_features": top3,
        "seq_health_tail": [float(v) for v in y],
    }

def output_fn(prediction, accept="application/json"):
    body = json.dumps(prediction).encode("utf-8")
    return body, accept
