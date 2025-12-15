
import os
import json
import boto3
import logging
from decimal import Decimal
from typing import Any, Dict

# --- Logging setup ---
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# --- Config ---
sns = boto3.client("sns")
TOPIC_ARN = os.environ.get("TOPIC_ARN","arn:aws:sns:us-east-1:893994910980:AppPulseAlert")

def _get_float_env(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        logger.warning(json.dumps({"msg": "Invalid float in env", "env": name, "value": v}))
        return default

HEALTH_THRESHOLD = _get_float_env("HEALTH_THRESHOLD", 0.2)
ETA_THRESHOLD = _get_float_env("ETA_THRESHOLD", 120.0)

def to_float(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, Decimal):
        return float(v)
    try:
        return float(v)
    except Exception:
        return None

def _read_ddb_attr(img: Dict[str, Dict[str, Any]], name: str) -> Any:
    """
    Safely read DynamoDB Streams attribute supporting types S/N.
    Returns Python native type or None.
    """
    attr = img.get(name, {})
    if "S" in attr:
        return attr["S"]
    if "N" in attr:
        # Return raw string as number-like; caller can to_float it
        return attr["N"]
    # Add other types as needed (BOOL, M, L, etc.)
    return None

def lambda_handler(event, context):
    if not TOPIC_ARN:
        logger.error(json.dumps({"error": "TOPIC_ARN is not set"}))
        # Fail fast to surface misconfig, but do not crash repeatedly if using retries
        return {"ok": False, "alerts_sent": 0, "error": "Missing TOPIC_ARN"}

    alerts_sent = 0
    records = event.get("Records", [])
    for rec in records:
        event_name = rec.get("eventName")
        if event_name not in ("INSERT", "MODIFY"):
            continue

        new_img = rec.get("dynamodb", {}).get("NewImage", {})
        if not new_img:
            logger.info(json.dumps({"msg": "Skipping record without NewImage"}))
            continue

        host_raw   = _read_ddb_attr(new_img, "host")
        time_raw   = _read_ddb_attr(new_img, "time")
        health_raw = _read_ddb_attr(new_img, "health_score")
        eta_raw    = _read_ddb_attr(new_img, "eta_minutes_to_threshold")

        host   = str(host_raw) if host_raw is not None else "UNKNOWN"
        ts     = str(time_raw) if time_raw is not None else None
        health = to_float(health_raw)
        eta    = to_float(eta_raw)

        bad_health = (health is not None) and (health < HEALTH_THRESHOLD)
        eta_short  = (eta is not None) and (eta >= 0) and (eta < ETA_THRESHOLD)

        # Optional: If eta is None or negative, you may still want an alert when health is bad
        # eta_short = (eta is None) or (eta < ETA_THRESHOLD)

        reason = {
            "bad_health": bad_health,
            "eta_short": eta_short,
            "thresholds": {
                "health_threshold": HEALTH_THRESHOLD,
                "eta_threshold": ETA_THRESHOLD
            }
        }

        if bad_health and eta_short:
            msg = {
                "title": f"AppPulse ALERT for {host}",
                "time": ts,
                "host": host,
                "health_score": health,
                "eta_minutes_to_threshold": eta,
                "condition": f"health_score<{HEALTH_THRESHOLD} AND ETA<{ETA_THRESHOLD}"
            }

            try:
                sns.publish(
                    TopicArn=TOPIC_ARN,
                    Subject=f"ALERT: {host} (health<{HEALTH_THRESHOLD}, eta<{ETA_THRESHOLD})",
                    Message=json.dumps(msg, default=str, indent=2),
                    MessageAttributes={
                        "host": {"DataType": "String", "StringValue": host},
                        "severity": {"DataType": "String", "StringValue": "high" if health is not None and health < (HEALTH_THRESHOLD / 2) else "medium"},
                        "eventTime": {"DataType": "String", "StringValue": ts or ""},
                    },
                )
                alerts_sent += 1
                logger.info(json.dumps({"msg": "Alert published", "host": host, "time": ts, "health": health, "eta": eta}))
            except Exception as e:
                logger.error(json.dumps({
                    "error": "SNS publish failed",
                    "exception": str(e),
                    "host": host,
                    "time": ts,
                    "health": health,
                    "eta": eta
                }))
        else:
            logger.info(json.dumps({
                "msg": "No alert",
                "host": host,
                "time": ts,
                "health": health,
                "eta": eta,
                "reason": reason
            }))

    return {"ok": True, "alerts_sent": alerts_sent, "processed": len(records)}
