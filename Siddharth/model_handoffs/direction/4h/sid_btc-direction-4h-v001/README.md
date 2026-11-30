# BTCUSDT 4-hour direction | sid_btc-direction-4h-v001

Owner Sid. Frozen 2024 Q4 R6 CatBoost classifier. Python 3.13.9. Predict p_up, the probability that BTCUSDT f066 VWAP rises between t+1 and t+241 minutes. Flat returns are non-up.

Use features.json for ordered canonical Handoff 4 features, units, source references, availability and validity rules. At each UTC minute supply the guarded point-in-time features and the latest input availability. Represent missing values with JSON null. Upstream computes the exact Handoff 4 arena definitions. The adapter validates inputs, casts to float32, verifies both artifacts and applies the original held-out logit calibration.

## Replay

Retrieve model.cbm and calibration.json into the same artifact folder. From this handoff directory run:

```powershell
python -m pip install -r requirements.txt
python predict.py --input example_input.json --artifact-dir "C:/path/to/direction_artifacts" --output replay_output.json
```

Compare p_up against expected_output.json with absolute tolerance 1e-9 and relative tolerance 1e-10. The included example is synthetic. The checkpoint and historical run hashes are in manifest.json. The original training Git SHA was unavailable. evaluation.json reports chronological pooled and quarterly scores. At 4h, R6 underperformed the R1 baseline on probability log loss.
