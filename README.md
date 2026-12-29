# FYP-Data-Analytics-Horse-Racing
Hong Kong horse-racing prediction, WIN-betting evaluation, and timestamped money-flow research capstone.

## Semester 2 upgrade: rolling origins and market-anchored shrinkage

`02_Analysis_Project/scripts/semester2_upgrade.py` implements the next central modeling step from the interim plan without changing the frozen interim analysis. It adds:

- Three expanding-window rolling-origin evaluations: 2022/23, 2023/24, and 2024/25.
- Chronological inner validation for ridge-penalty, temperature, and shrinkage selection within each development window.
- A market-anchored candidate: `softmax(log(q) + gamma * (log(p) - log(q)))`, where `gamma=0` is the calibrated market and `gamma=1` is the calibrated Combined Logit.
- A pooled shrinkage weight fitted only on rolling out-of-sample predictions through 2024/25; no 2025/26 test outcomes are used to fit it.
- A strict reproduction check against the frozen Combined Logit test predictions before new results are accepted.
- Meeting-cluster paired intervals for race log loss, Brier loss, and top-one strike rate.

### Current finding

| Outer validation | Market log loss | Combined Logit | Shrinkage | Fold gamma |
|---|---:|---:|---:|---:|
| 2022/23 | 1.987697 | 2.024963 | 1.993745 | 0.259454 |
| 2023/24 | 2.020817 | 2.027578 | 2.020477 | 0.067586 |
| 2024/25 | 1.988741 | 2.002172 | 1.990301 | 0.238490 |

The fitted weight varies across folds, and the rolling predictions jointly select **pooled gamma = 0**. Therefore, the 2025/26 shrinkage candidate falls back exactly to the calibrated market (log loss **2.032094**). This is evidence that stable incremental information has **not** been established; it is not proof that fundamentals can never add value. The interim test still requires confirmation on genuinely new data, and final archived odds do not establish betting executability.

### Reproduce

Run from `02_Analysis_Project/`:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/semester2_upgrade.py --bootstrap 5000
python3 -m unittest discover -s tests -v
```

New files are written only to `results/semester2_upgrade/`:

- `rolling_origin_metrics.csv`
- `rolling_origin_predictions.csv`
- `rolling_origin_paired_intervals.csv`
- `rolling_origin_penalty_trials.csv`
- `shrinkage_test_metrics.csv`
- `shrinkage_test_predictions.csv`
- `shrinkage_test_paired_intervals.csv`
- `semester2_upgrade_summary.json`

The original `scripts/analyze.py`, `results/model_metrics.csv`, `results/test_predictions.csv`, report, and presentation remain the frozen interim baseline.
