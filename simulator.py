# telemetry_lib.py — Refactored for 30s emission & one-record-per-file (24x7)
# Runs indefinitely until you stop the Jupyter kernel.
import os, json, math, time, datetime
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import boto3
from botocore.exceptions import ClientError

# ---------- Config via environment ----------
AWS_REGION = os.getenv('AWS_REGION', 'ap-south-1')
BUCKET_NAME = os.getenv('BUCKET_NAME', 'app-pulse-dataset')
FEATURES_PATH = Path(os.getenv('FEATURES_PATH', 'dataset/features.json'))
DATASET_PATH = Path(os.getenv('DATASET_PATH', 'dataset/system-1.csv'))
TIMEZONE = os.getenv('TIMEZONE', 'Asia/Kolkata')  # for human-readable timestamps

NOISE_SCALE_GLOBAL = float(os.getenv('NOISE_SCALE_GLOBAL', '0.02'))
DRIFT_SCALE_GLOBAL = float(os.getenv('DRIFT_SCALE_GLOBAL', '0.05'))
DIURNAL_AMPL_SCALE = float(os.getenv('DIURNAL_AMPL_SCALE', '0.06'))

SCENARIO_PROBS = json.loads(os.getenv('SCENARIO_PROBS', json.dumps({
    "cpu_spike": 0.10,
    "io_burst": 0.25,
    "mem_pressure": 0.20,
    "cache_flush": 0.10,
    "swap_storm": 0.08,
    "ctx_switch_storm": 0.12,
    "load_surge": 0.25,
})))

# ---------- Helpers ----------
def _load_features_meta(path: Path) -> dict:
    """Load features.json and return dict with the 'features' list."""
    meta = json.loads(path.read_text(encoding='utf-8'))
    if 'features' not in meta or not meta['features']:
        raise RuntimeError("features.json must include non-empty 'features' list")
    return meta

def _compute_feature_stats(df: pd.DataFrame, features: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute basic stats used for bounded sampling and diurnal patterns."""
    stats: Dict[str, Dict[str, float]] = {}
    q05 = df[features].quantile(0.05)
    q95 = df[features].quantile(0.95)
    mn = df[features].min()
    mx = df[features].max()
    mu = df[features].mean()
    sd = df[features].std().replace(0, np.nan)

    for f in features:
        s = {
            'min': float(mn[f]),
            'max': float(mx[f]),
            'q05': float(q05[f]),
            'q95': float(q95[f]),
            'mean': float(mu[f]),
            'std': float(sd[f]) if not np.isnan(sd[f]) else float((mx[f]-mn[f]) / 10.0)
        }
        s['nonneg'] = s['min'] >= 0.0
        stats[f] = s
    return stats

# ---------- S3 helpers ----------
def ensure_bucket(s3, bucket: str, region: str):
    """Ensure S3 bucket exists; create if missing (simple dev convenience)."""
    try:
        s3.head_bucket(Bucket=bucket)
        return True
    except ClientError:
        if region == 'us-east-1':
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={'LocationConstraint': region})
        return True

def s3_put_json(s3, bucket: str, key: str, record: dict):
    body = (json.dumps(record, separators=(',', ':')) + "\n").encode('utf-8')
    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType='application/json')

def s3_object_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False

# ---------- Anomaly & sample generation ----------
def _choose_scenarios(features: List[str]) -> List[str]:
    names = list(SCENARIO_PROBS.keys())
    weights = np.array([SCENARIO_PROBS[n] for n in names], dtype=np.float32)
    if weights.sum() <= 0:
        return []
    weights = weights / weights.sum()
    # Choose 0–2 scenarios per emission with given probabilities
    k = np.random.choice([0, 1, 2], p=[0.5, 0.35, 0.15])
    if k == 0:
        return []
    return list(np.random.choice(names, size=k, replace=False, p=weights))

def _apply_anomaly(values: np.ndarray, features: List[str],
                   stats: Dict[str, Dict[str, float]], scenarios: List[str]) -> np.ndarray:
    idx = {f: i for i, f in enumerate(features)}
    v = values.copy()

    for sc in scenarios:
        if sc == 'cpu_spike':
            for key, mult in (("cpu-user", 1.5), ("cpu-system", 1.3), ("cpu-iowait", 1.2)):
                if key in idx:
                    j = idx[key]; v[j] *= mult

        elif sc == 'io_burst':
            for k in [f for f in features if f.startswith('disk-')]:
                j = idx[k]; v[j] *= np.random.uniform(1.3, 1.7)

        elif sc == 'mem_pressure':
            for k in ['sys-mem-available', 'sys-mem-free']:
                if k in idx:
                    j = idx[k]; v[j] = max(v[j] - 0.2*stats[k]['std'], 0.0)
            for k in ['sys-mem-cache', 'sys-mem-buffered']:
                if k in idx:
                    j = idx[k]; v[j] *= np.random.uniform(0.90, 0.98)

        elif sc == 'cache_flush':
            if 'sys-mem-cache' in idx:
                j = idx['sys-mem-cache']; v[j] *= np.random.uniform(0.6, 0.85)
            for k in ['disk-bytes-written', 'disk-io-write']:
                if k in idx:
                    j = idx[k]; v[j] *= np.random.uniform(1.2, 1.6)

        elif sc == 'swap_storm':
            if 'sys-mem-swap-free' in idx:
                j = idx['sys-mem-swap-free']; v[j] *= np.random.uniform(0.70, 0.90); v[j] = max(v[j], 0.0)
            for k in ['disk-io-read', 'disk-io-write', 'disk-io-time', 'disk-bytes-read', 'disk-bytes-written']:
                if k in idx:
                    j = idx[k]; v[j] *= np.random.uniform(1.2, 1.5)

        elif sc == 'ctx_switch_storm':
            for k in ['sys-context-switch-rate', 'sys-interrupt-rate', 'sys-fork-rate']:
                if k in idx:
                    j = idx[k]; v[j] *= np.random.uniform(1.3, 1.8)

        elif sc == 'load_surge':
            for k, mult in [('load-1m', (1.3, 1.6)), ('load-5m', (1.2, 1.5)), ('load-15m', (1.1, 1.3))]:
                if k in idx:
                    j = idx[k]; v[j] *= np.random.uniform(*mult)

    # Clip to sane ranges
    for j, f in enumerate(features):
        s = stats[f]
        v[j] = float(np.clip(v[j], s['q05'], s['q95']))
        v[j] = float(np.clip(v[j], s['min'], s['max']))
        if s['nonneg']:
            v[j] = max(v[j], 0.0)
    return v

def _sample_once(features: List[str], stats: Dict[str, Dict[str, float]],
                 second_since_midnight: int) -> Dict:
    """Generate a single metric vector representing the system state at this 'second'."""
    vals = []
    phase = (2 * math.pi) * (second_since_midnight / 86400.0)  # daily sinusoid
    sinv = math.sin(phase)

    for f in features:
        s = stats[f]
        base = s['mean']
        ampl = DIURNAL_AMPL_SCALE * s['std'] * (1.0 if f.startswith(('cpu-', 'load-')) else 0.5)
        drift = DRIFT_SCALE_GLOBAL * s['std'] * (second_since_midnight / 86400.0 - 0.5)
        noise = np.random.normal(0.0, NOISE_SCALE_GLOBAL * s['std'])
        v = base + ampl * sinv + drift + noise
        if s['nonneg']:
            v = max(v, 0.0)
        vals.append(v)

    values = np.array(vals, dtype=np.float32)
    scenarios = _choose_scenarios(features)
    values = _apply_anomaly(values, features, stats, scenarios)

    return {
        'values': values.tolist(),
        'scenarios_applied': scenarios
    }

# ---------- Time helpers ----------
def _now_components_ist():
    """Return date parts and epoch seconds for the current time in IST and UTC."""
    now_utc = datetime.datetime.utcnow().replace(tzinfo=datetime.timezone.utc)
    # IST is UTC+5:30
    ist = now_utc.astimezone(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
    yyyy = f"{ist.year:04d}"; mm = f"{ist.month:02d}"; dd = f"{ist.day:02d}"
    midnight = ist.replace(hour=0, minute=0, second=0, microsecond=0)
    sec_since_midnight = int((ist - midnight).total_seconds())
    epoch_sec = int(now_utc.timestamp())
    return yyyy, mm, dd, sec_since_midnight, epoch_sec, ist.isoformat(), now_utc.isoformat()

def _sleep_to_next_30s_boundary():
    """Sleep exactly until the next 30-second boundary."""
    now = time.time()
    next_emit = math.ceil(now / 30.0) * 30.0
    delay = max(0.0, next_emit - now)
    time.sleep(delay)

# ---------- Main (24x7 loop) ----------
def run_forever():
    """
    Continuously emit one metric record every 30 seconds (one JSON object per file).
    Runs until interrupted (Ctrl+Stop in Jupyter).
    """
    s3 = boto3.client('s3', region_name=AWS_REGION)
    ensure_bucket(s3, BUCKET_NAME, AWS_REGION)

    # Load features + stats
    meta = _load_features_meta(FEATURES_PATH)
    features: List[str] = meta['features']

    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH)
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing features: {missing}")
    else:
        # Synthetic baseline if no dataset is provided
        df = pd.DataFrame({f: np.random.normal(0.0, 1.0, size=2000) for f in features})

    stats = _compute_feature_stats(df, features)

    print(f"[startup] region={AWS_REGION} bucket={BUCKET_NAME} features={len(features)}", flush=True)
    print("[startup] emitting one record every 30s; one JSON per file; press Stop to terminate.", flush=True)

    # Align to next 30-second tick
    _sleep_to_next_30s_boundary()

    while True:
        try:
            yyyy, mm, dd, sec, epoch_sec, ts_ist, ts_utc = _now_components_ist()

            # One record for the 'emit second'
            sample = _sample_once(features, stats, sec)
            record = {
                'timestamp_utc': ts_utc,
                'timestamp_ist': ts_ist,
                'epoch_second_utc': epoch_sec,      # canonical second identifier
                'second_since_midnight_ist': sec,   # useful for diurnal logic
                'features_order': features,
                **sample
            }

            # One-file-per-second: simulator/YYYY/MM/DD/<epoch_second>.json
            key = f"simulator/{yyyy}/{mm}/{dd}/{epoch_sec}.json"

            # Idempotence: don't overwrite if the file already exists for this second
            if not s3_object_exists(s3, BUCKET_NAME, key):
                s3_put_json(s3, BUCKET_NAME, key, record)
                print(f"[emit] {ts_ist} -> s3://{BUCKET_NAME}/{key}", flush=True)
            else:
                print(f"[skip] already exists: s3://{BUCKET_NAME}/{key}", flush=True)

            # Sleep until next 30s boundary
            _sleep_to_next_30s_boundary()

        except Exception as e:
            print(f"[error] {e}", flush=True)
            # small backoff to avoid hot-loop on persistent errors
            time.sleep(2.0)


if __name__ == "__main__":
    run_forever()