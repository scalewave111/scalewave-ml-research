"""Replay a frozen BTCUSDT magnitude head on point-in-time arena features."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent


def instant(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("Timestamp must include a UTC offset")
    return stamp.astimezone(timezone.utc)


def predict(row, artifact_dir):
    spec = json.loads((HERE / "manifest.json").read_text())
    feature_file = HERE / "features.json"
    if hashlib.sha256(feature_file.read_bytes()).hexdigest() != spec["feature_contract_sha256"]:
        raise ValueError("Feature contract checksum mismatch")
    names = [entry["field_id"] for entry in json.loads(feature_file.read_text())]
    features = row["features"]
    if row["symbol"] != spec["symbol"] or row["horizon"] != spec["horizon"] or set(features) != set(names):
        raise ValueError("Unexpected symbol or feature set")
    decision = instant(row["forecast_time_utc"])
    if decision.second or decision.microsecond or instant(row["input_available_at_max"]) > decision:
        raise ValueError("Invalid minute or late input")
    values = [features[name] for name in names]
    if any(v is not None and (type(v) not in (float, int) or not math.isfinite(v)) for v in values):
        raise ValueError("Use finite numeric feature values or null")
    artifact = spec["artifacts"][0]
    weights = artifact_dir / artifact["file"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != artifact["sha256"]:
        raise ValueError("Model checksum mismatch")
    model = lgb.Booster(model_file=str(weights))
    if model.num_feature() != len(names):
        raise ValueError("Model dimension mismatch")
    value = float(model.predict(np.asarray([values], dtype=np.float32), num_threads=1)[0])
    if not math.isfinite(value):
        value = spec["fallback_magnitude_bps"]
    return dict(symbol=row["symbol"], forecast_time_utc=row["forecast_time_utc"], horizon=spec["horizon"],
                model_version=spec["model_version"], net_magnitude_bps=max(0.0, value))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--artifact-dir", type=Path, required=True)
    cli.add_argument("--input", type=Path, default=HERE / "example_input.json")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = predict(json.loads(args.input.read_text()), args.artifact_dir)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
