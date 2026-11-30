"""Replay a frozen BTCUSDT direction head on point-in-time arena features."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from catboost import CatBoostClassifier
from scipy.special import expit, logit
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
    for artifact in spec["artifacts"]:
        path = artifact_dir / artifact["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Artifact checksum mismatch for {path.name}")
    model = CatBoostClassifier().load_model(str(artifact_dir / "model.cbm"))
    calibration = json.loads((artifact_dir / "calibration.json").read_text())
    inputs = np.asarray([values], dtype=np.float32)
    raw = model.predict_proba(inputs, thread_count=1)[0, 1]
    center = logit(calibration["prior"])
    offset = logit(np.clip(raw, 1e-6, 1 - 1e-6)) - center
    probability = float(expit(center + calibration["scale"] * offset))
    return dict(symbol=row["symbol"], forecast_time_utc=row["forecast_time_utc"], horizon=spec["horizon"],
                model_version=spec["model_version"], p_up=probability)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--artifact-dir", type=Path, required=True)
    cli.add_argument("--input", type=Path, default=HERE / "example_input.json")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = predict(json.loads(args.input.read_text()), args.artifact_dir)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
