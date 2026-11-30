# BTCUSDT 4h magnitude, R6

Owner Siddharth. Frozen checkpoint 2024 Q4. Python 3.12.5. Output is the predicted median absolute forward return before fees, in basis points. At decision minute t the target is `abs(10000 * (f066_minute_VWAP[t+241]/f066_minute_VWAP[t+1] - 1))`. The reference price is the BTCUSDT f066 minute VWAP.

## Replay

Retrieve `h240_magnitude.txt` from the matching model artifact and place it in a local folder. From this handoff directory run:

```powershell
python -m pip install -r requirements.txt
python predict.py --artifact-dir "C:/path/to/weights" --input example_input.json --output replay_output.json
```

Compare the returned metadata and net_magnitude_bps to expected_output.json with absolute tolerance 1e-9 and relative tolerance 1e-10. The supplied fixture uses synthetic inputs. The adapter was also compared to three saved historical predictions for this horizon.

## Input contract

Supply a single UTC minute, BTCUSDT, the latest input availability timestamp, and the named canonical Handoff 4 arena features. features.json gives their exact model order, source fields, scopes, availability and validity rules. Their original calculations are defined by the catalog and reference definitions in HANDOFF_4_ML_RESEARCH_V1_MINUTE. Upstream must enforce these per-source rules at decision time and supply JSON null for unavailable or invalid values. The adapter reorders features by name and converts to float32. It rejects late rows and invalid numbers. It uses native tree missing-value routing, a training baseline for nonfinite outputs and a zero floor.

## Evidence

evaluation.json distinguishes pooled R6 walk-forward metrics from each individual quarter. manifest.json identifies the training sources by hash. The training Git SHA was unavailable. Model weights are distributed separately through the team artifact store.

The SOL-style net_magnitude_bps field denotes absolute price movement before trading fees. The artifact is the original BTC R6 LightGBM checkpoint.
