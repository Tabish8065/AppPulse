
import os
import json
import time
import datetime
from typing import List, Tuple, Dict, Any
import logging
import re

import boto3
from botocore.exceptions import ClientError, BotoCoreError
from botocore.config import Config
import math

# ========= Env & Clients =========
S3_BUCKET = os.getenv("S3_BUCKET", "app-pulse-dataset")
SIM_PREFIX = os.getenv("SIM_PREFIX", "simulator")  # simulator base prefix
FEATURES_S3_KEY = os.getenv("FEATURES_S3_KEY", "features.json")  # model's feature order
SAGEMAKER_ENDPOINT = os.getenv("SAGEMAKER_ENDPOINT", "apppulse-endpoint")
DDB_TABLE = os.getenv("DDB_TABLE", "app_pulse_results")
HOST_NAME = os.getenv("HOST_NAME", "GLOBAL")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
TIMESTREAM_DB = os.getenv("TIMESTREAM_DB", "apppulsetimestream")
TIMESTREAM_TABLE = os.getenv("TIMESTREAM_TABLE", "HealthMetrics")

_feature_key_re = re.compile(r"[^A-Za-z0-9_]")

# Configure logging
logger = logging.getLogger()
for h in logger.handlers:
    logger.removeHandler(h)
handler = logging.StreamHandler()
formatter = logging.Formatter(
    fmt='%(asctime)s %(levelname)s %(message)s',
    datefmt='%Y-%m-%dT%H:%M:%S%z'
)
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

# Boto3 clients with higher retries
boto_cfg = Config(
    retries={'max_attempts': 5, 'mode': 'standard'},
    connect_timeout=5,
    read_timeout=20
)
s3 = boto3.client("s3", config=boto_cfg)
smr = boto3.client("sagemaker-runtime", config=boto_cfg)
ddb = boto3.client("dynamodb", config=boto_cfg)
tsw = boto3.client("timestream-write", config=boto_cfg)
cloudwatch = boto3.client("cloudwatch", config=boto_cfg)


# ========= Helpers =========

def _to_dt_from_epoch(epoch_sec: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(epoch_sec, tz=datetime.timezone.utc)

def _put_metric_batches(namespace: str, metric_data: list[dict]):
    # CloudWatch now supports up to 1000 MetricDatum per request (and 1MB payload).
    # We'll be safe and chunk at 1000.
    CHUNK = 1000
    for i in range(0, len(metric_data), CHUNK):
        batch = metric_data[i:i+CHUNK]
        cloudwatch.put_metric_data(Namespace=namespace, MetricData=batch)

def _publish_cloudwatch_metrics(
    host: str,
    epoch_second_utc: int,
    feats_alpha: list[str],
    vals_alpha: list[float],
    health_score: float,
    eta_minutes: float,
):
    ts = _to_dt_from_epoch(epoch_second_utc)

    # 1) Features (22 metrics) under AppPulse/Features
    feature_datums = []
    for f, v in zip(feats_alpha, vals_alpha):
        metric_name = _sanitize_feature_name(f)  # you already have this
        feature_datums.append({
            "MetricName": metric_name,
            "Dimensions": [{"Name": "Host", "Value": host}],
            "Timestamp": ts,
            "Value": float(v),
            "Unit": "None",
            # Optional: "StorageResolution": 60 (default is standard 1-minute)
        })

    # 2) Health namespace: HealthScore + ETASeconds
    eta_seconds = float(eta_minutes) * 60.0
    health_datums = [
        {
            "MetricName": "HealthScore",
            "Dimensions": [{"Name": "Host", "Value": host}],
            "Timestamp": ts,
            "Value": float(health_score),
            "Unit": "Percent",
        },
        {
            "MetricName": "ETASeconds",
            "Dimensions": [{"Name": "Host", "Value": host}],
            "Timestamp": ts,
            "Value": eta_seconds,
            "Unit": "Seconds",
        },
    ]

    _log_kv("CLOUDWATCH_PUBLISH_ATTEMPT", features=len(feature_datums), health=len(health_datums))

    # Send in two requests (by namespace)
    _put_metric_batches("AppPulse/Features", feature_datums)
    _put_metric_batches("AppPulse/Health", health_datums)

    _log_kv("CLOUDWATCH_PUBLISH_OK", total=len(feature_datums) + len(health_datums))

def _normalize_eta(value) -> float:
    """
    Return a finite numeric ETA for storage:
    - If value is None, NaN, or ±Infinity -> return -1.0
    - Else return float(value)
    """
    try:
        x = float(value)
        if math.isfinite(x):
            return x
        # Infinity or NaN -> sentinel
        return -1.0
    except Exception:
        # Non-numeric -> sentinel
        return -1.0

def _write_timestream_multi_measure(
    host: str,
    epoch_second_utc: int,
    health_score: float,
    eta_minutes: float,
    feats_alpha: list[str],
    vals_alpha: list[float],
    version: int | None = None
) -> None:
    """
    Write one multi-measure record:
      Dimensions: host
      MeasureName: 'system_health'
      MeasureValues: health_score, eta_minutes_to_threshold, and all telemetry features (alpha-sorted)
      MeasureValueType: MULTI
      Time: epoch_second_utc (SECONDS)

    Uses WriteRecords API (supports upserts via Version).  [4](https://docs.aws.amazon.com/timestream/latest/developerguide/API_WriteRecords.html)
    """
    # Build measure values: health + eta + telemetry features
    measure_values = [
        {"Name": "health_score", "Value": str(float(health_score)), "Type": "DOUBLE"},
        {"Name": "eta_minutes_to_threshold", "Value": str(float(eta_minutes)), "Type": "DOUBLE"},
    ]
    for f, v in zip(feats_alpha, vals_alpha):
        mv_name = _sanitize_feature_name(f)  # ensure valid key name
        measure_values.append({"Name": mv_name, "Value": str(float(v)), "Type": "DOUBLE"})

    record = {
        "Dimensions": [{"Name": "host", "Value": host}],
        "MeasureName": "system_health",
        "MeasureValueType": "MULTI",        # multi-measure record  [5](https://docs.aws.amazon.com/timestream/latest/developerguide/API_MeasureValue.html)
        "MeasureValues": measure_values,    # only allowed when MeasureValueType == MULTI  [5](https://docs.aws.amazon.com/timestream/latest/developerguide/API_MeasureValue.html)
        "Time": str(int(epoch_second_utc)),
        "TimeUnit": "SECONDS",
    }

    if version is not None:
        record["Version"] = int(version)   # optional upsert control  [4](https://docs.aws.amazon.com/timestream/latest/developerguide/API_WriteRecords.html)

    try:
        resp = tsw.write_records(
            DatabaseName=TIMESTREAM_DB,
            TableName=TIMESTREAM_TABLE,
            Records=[record],
        )
        _log_kv("TIMESTREAM_WRITE_OK",
                db=TIMESTREAM_DB, table=TIMESTREAM_TABLE,
                epoch=epoch_second_utc, measures=len(measure_values))
    except tsw.exceptions.RejectedRecordsException as e:
        # Typical when Version is not greater than existing version, or schema mismatch  [4](https://docs.aws.amazon.com/timestream/latest/developerguide/API_WriteRecords.html)
        _log_kv("TIMESTREAM_WRITE_REJECTED", error=str(e))
        raise
    except (ClientError, BotoCoreError) as e:
        _log_kv("TIMESTREAM_WRITE_ERR", error=str(e))
        raise
# --- Inside your lambda_handler, right after model_out is computed ---

def _sanitize_feature_name(name: str) -> str:
    # Timestream imposes naming constraints; keep it simple: letters, numbers, underscore
    # e.g., "CPU Utilization%" -> "CPU_Utilization_"
    return _feature_key_re.sub("_", name)


def _log_kv(event: str, **kwargs):
    """Emit structured key=value log lines for easy CloudWatch Insights querying."""
    kv = " ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in kwargs.items())
    logger.info(f"{event} {kv}")


def _read_json_obj(bucket: str, key: str) -> dict:
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        body = obj["Body"].read().decode("utf-8")
        data = json.loads(body.strip())
        _log_kv("S3_READ_OK", bucket=bucket, key=key, size=len(body))
        return data
    except ClientError as e:
        _log_kv("S3_READ_ERR", bucket=bucket, key=key, error=str(e))
        raise
    except Exception as e:
        _log_kv("S3_READ_ERR_GENERIC", bucket=bucket, key=key, error=str(e))
        raise


def _key_for_epoch(epoch_sec: int) -> str:
    dt_utc = datetime.datetime.utcfromtimestamp(epoch_sec)
    yyyy = dt_utc.year
    mm = f"{dt_utc.month:02d}"
    dd = f"{dt_utc.day:02d}"
    return f"{SIM_PREFIX}/{yyyy}/{mm}/{dd}/{epoch_sec}.json"


def _load_model_features(bucket: str, key: str) -> List[str]:
    start = time.time()
    _log_kv("FEATURES_LOADING", bucket=bucket, key=key)
    obj = s3.get_object(Bucket=bucket, Key=key)
    meta = json.loads(obj["Body"].read().decode("utf-8"))
    feats = meta.get("features")
    if not feats or not isinstance(feats, list):
        _log_kv("FEATURES_ERR", bucket=bucket, key=key, meta=meta)
        raise RuntimeError("features.json missing 'features' list")
    _log_kv("FEATURES_LOADED", count=len(feats), elapsed_ms=int((time.time() - start) * 1000))
    return feats


def _build_window_series(trigger_epoch_sec: int, window_size: int = 90, step_sec: int = 30
) -> Tuple[List[str], List[List[float]], List[int], str, dict]:
    """
    Returns:
      features_order_from_files, series_rows_in_time_order (90xF, oldest->newest),
      epochs_ok (list of epoch seconds read),
      trigger_key (S3 key for latest),
      latest_record (JSON dict from triggering file)
    """
    keys = []
    for i in range(window_size):
        back = (window_size - 1 - i) * step_sec
        epoch = trigger_epoch_sec - back
        keys.append((epoch, _key_for_epoch(epoch)))

    rows: List[List[float]] = []
    feature_order_seen: List[str] = []
    epochs_ok: List[int] = []
    latest_record: dict = {}
    missing_keys: List[str] = []

    for idx, (ep, key) in enumerate(keys):
        try:
            rec = _read_json_obj(S3_BUCKET, key)
        except ClientError as e:
            missing_keys.append(key)
            logger.warning(f"[warn] missing {key}: {e}")
            continue

        feats = rec.get("features_order", [])
        vals = rec.get("values", [])
        if not feature_order_seen:
            feature_order_seen = feats[:]  # take feature order from first found row
        rows.append(vals)
        epochs_ok.append(ep)

        if ep == trigger_epoch_sec:
            latest_record = rec  # the current metric snapshot

    trigger_key = _key_for_epoch(trigger_epoch_sec)
    _log_kv("WINDOW_PROGRESS",
            target_size=window_size,
            step_sec=step_sec,
            rows=len(rows),
            found_epochs=len(epochs_ok),
            missing=len(missing_keys),
            missing_samples=missing_keys[:5])  # show only first 5
    return feature_order_seen, rows, epochs_ok, trigger_key, latest_record


def _alphabetical_sort(feats: List[str], values: List[float]) -> Tuple[List[str], List[float]]:
    pair = sorted(zip(feats, values), key=lambda x: x[0])
    sorted_feats = [k for k, _ in pair]
    sorted_vals  = [v for _, v in pair]
    return sorted_feats, sorted_vals


def _reindex_to_model_order(series_feats: List[str], series_rows: List[List[float]], model_feats: List[str]) -> List[List[float]]:
    pos = {f: i for i, f in enumerate(series_feats)}
    missing = [f for f in model_feats if f not in pos]
    if missing:
        _log_kv("REINDEX_ERR_MISSING_FEATURES", missing=missing, series_feats=series_feats, model_feats=model_feats)
        raise RuntimeError(f"Series missing features required by model: {missing}")
    reindexed: List[List[float]] = []
    for r in series_rows:
        reindexed.append([r[pos[f]] for f in model_feats])
    _log_kv("REINDEX_DONE", rows=len(reindexed), features=len(model_feats))
    return reindexed


def _invoke_endpoint(series_model_order: List[List[float]]) -> dict:
    payload = {"series": series_model_order, "host": HOST_NAME}
    body = json.dumps(payload).encode("utf-8")
    start = time.time()
    try:
        resp = smr.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT,
            ContentType="application/json",
            Body=body
        )
        out_raw = resp["Body"].read().decode("utf-8")
        out = json.loads(out_raw)
        _log_kv("SAGEMAKER_INVOKE_OK",
                endpoint=SAGEMAKER_ENDPOINT,
                elapsed_ms=int((time.time() - start) * 1000),
                response_keys=list(out.keys()))
        return out
    except (ClientError, BotoCoreError) as e:
        _log_kv("SAGEMAKER_INVOKE_ERR", endpoint=SAGEMAKER_ENDPOINT, error=str(e))
        raise
    except Exception as e:
        _log_kv("SAGEMAKER_INVOKE_ERR_GENERIC", endpoint=SAGEMAKER_ENDPOINT, error=str(e))
        raise


def _put_ddb_item_current_metric(host: str,
                                 end_epoch: int,
                                 start_epoch: int,
                                 feats_alpha: List[str],
                                 vals_alpha: List[float],
                                 model_out: dict,
                                 trigger_key: str):
    """
    Persist only the current metric (alphabetical) + model response.
    Partition key: host (String)
    Sort key: epoch_second_utc (Number)
    """
    # Defensive: ensure lengths match
    if len(feats_alpha) != len(vals_alpha):
        _log_kv("DDB_ITEM_ERR_LENGTH_MISMATCH",
                feats_len=len(feats_alpha), vals_len=len(vals_alpha))
        raise RuntimeError("features_alphabetical and values_alphabetical lengths differ")
    
    eta_raw = model_out.get("eta_minutes_to_threshold", float("inf"))
    eta_norm = _normalize_eta(eta_raw)  # <-- normalize to finite

    item = {
        "host": {"S": host},
        "epoch_second_utc": {"N": str(end_epoch)},
        "window_start_epoch": {"N": str(start_epoch)},
        "window_end_epoch": {"N": str(end_epoch)},
        "features_alphabetical": {"L": [{"S": f} for f in feats_alpha]},
        "values_alphabetical": {"L": [{"N": str(float(x))} for x in vals_alpha]},
        "health_score": {"N": str(float(model_out.get("health_score", 0.0)))},
        "eta_minutes_to_threshold": {"N": str(eta_norm)},
        "raw_trigger_key": {"S": trigger_key}
    }
    if "top_features" in model_out and isinstance(model_out["top_features"], list):
        item["top_features"] = {
            "L": [
                {
                    "M": {
                        "feature": {"S": str(t.get("feature", ""))},
                        "error": {"N": str(float(t.get("error", 0.0)))}
                    }
                }
                for t in model_out["top_features"]
            ]
        }
    if "seq_health_tail" in model_out and isinstance(model_out["seq_health_tail"], list):
        item["seq_health_tail"] = {"L": [{"N": str(float(v))} for v in model_out["seq_health_tail"]]}

    # Preview small summary (not full item to avoid noisy logs)
    _log_kv("DDB_PUT_ATTEMPT",
            table=DDB_TABLE,
            host=host,
            epoch=end_epoch,
            health=item.get("health_score", {}).get("N"),
            features_count=len(feats_alpha))

    try:
        ddb.put_item(TableName=DDB_TABLE, Item=item)
        _log_kv("DDB_PUT_OK", table=DDB_TABLE, host=host, epoch=end_epoch)
    except ClientError as e:
        _log_kv("DDB_PUT_ERR", table=DDB_TABLE, host=host, epoch=end_epoch, error=str(e))
        raise
    except Exception as e:
        _log_kv("DDB_PUT_ERR_GENERIC", table=DDB_TABLE, host=host, epoch=end_epoch, error=str(e))
        raise


# ========= Handler =========
def lambda_handler(event: Dict[str, Any], context: Any):
    # Context/correlation
    logger.info("Lambda started successfully")
    request_id = getattr(context, "aws_request_id", "N/A")
    _log_kv("EVENT_RECEIVED", request_id=request_id, records=len(event.get("Records", [])))

    records = event.get("Records", [])
    if not records:
        _log_kv("EVENT_ABORT_NO_RECORDS", request_id=request_id)
        return {"ok": False, "reason": "no S3 records"}

    r0 = records[0]
    try:
        bucket = r0["s3"]["bucket"]["name"]
        key = r0["s3"]["object"]["key"]
    except KeyError as e:
        _log_kv("EVENT_PARSE_ERR", error=str(e), event_fragment=r0)
        return {"ok": False, "reason": "bad S3 event shape"}

    _log_kv("S3_TRIGGER", bucket=bucket, key=key, host=HOST_NAME, table=DDB_TABLE)

    # Read current metric to get epoch
    rec_latest = _read_json_obj(bucket, key)

    # Validate expected fields in the latest record
    if "epoch_second_utc" not in rec_latest:
        _log_kv("LATEST_METRIC_ERR_NO_EPOCH", record_keys=list(rec_latest.keys()))
        return {"ok": False, "reason": "latest record missing epoch_second_utc"}

    try:
        trigger_epoch = int(rec_latest.get("epoch_second_utc"))
    except Exception as e:
        _log_kv("LATEST_METRIC_ERR_EPOCH_CAST", epoch_value=rec_latest.get("epoch_second_utc"), error=str(e))
        return {"ok": False, "reason": "epoch_second_utc not castable to int"}

    _log_kv("LATEST_METRIC_READ", epoch=trigger_epoch)

    # Build 90-step window (oldest -> newest) for inference
    feats_seen, rows, epochs_ok, trigger_key, latest_record = _build_window_series(
        trigger_epoch, window_size=90, step_sec=30
    )

    if len(rows) < 90:
        _log_kv("WINDOW_ABORT", have=len(rows), need=90, trigger_key=trigger_key)
        return {"ok": False, "reason": "incomplete window", "rows": len(rows)}

    # Model feature order
    model_feats = _load_model_features(S3_BUCKET, FEATURES_S3_KEY)

    # Reindex window rows to model order for endpoint
    series_model = _reindex_to_model_order(feats_seen, rows, model_feats)

    # Invoke SageMaker endpoint
    model_out = _invoke_endpoint(series_model)

    # Prepare and persist ONLY the current metric (alphabetical)
    feats_cur = latest_record.get("features_order", [])
    vals_cur  = latest_record.get("values", [])
    if not isinstance(feats_cur, list) or not isinstance(vals_cur, list):
        _log_kv("LATEST_METRIC_ERR_BAD_FIELDS",
                feats_type=type(feats_cur).__name__, vals_type=type(vals_cur).__name__)
        return {"ok": False, "reason": "latest record missing features_order/values lists"}

    feats_alpha, vals_alpha = _alphabetical_sort(feats_cur, vals_cur)
    _log_kv("Starting to write in time stream", host=HOST_NAME)
    
    eta_raw = model_out.get("eta_minutes_to_threshold")  # may be None/Inf/string
    eta_norm = _normalize_eta(eta_raw)
    _log_kv("ETA_NORMALIZED", raw=eta_raw, normalized=eta_norm)
    
    # _publish_cloudwatch_metrics(
    #     host=HOST_NAME,
    #     epoch_second_utc=trigger_epoch,
    #     feats_alpha=feats_alpha,
    #     vals_alpha=vals_alpha,
    #     health_score=float(model_out.get("health_score", 0.0)),
    #     eta_minutes=float(eta_norm),
    # )

    # 1) Write to Timestream (multi-measure record)
    _write_timestream_multi_measure(
        host=HOST_NAME,
        epoch_second_utc=trigger_epoch,
        health_score=float(model_out.get("health_score", 0.0)),
        eta_minutes=eta_norm,
        feats_alpha=feats_alpha,
        vals_alpha=vals_alpha,
        # Optional: versioning if you expect late arrivals/updates; increase monotonically if re-writing same (host, time)
        version=None
    )

    _put_ddb_item_current_metric(
        host=HOST_NAME,
        end_epoch=trigger_epoch,
        start_epoch=min(epochs_ok) if epochs_ok else trigger_epoch - (90 - 1) * 30,
        feats_alpha=feats_alpha,
        vals_alpha=vals_alpha,
        model_out=model_out,
        trigger_key=trigger_key
    )

    result = {"ok": True, "epoch": trigger_epoch, "health": model_out.get("health_score")}
    _log_kv("LAMBDA_RESULT", **result)
    return result
