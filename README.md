# Data Analytics for Horse Racing

Public, anonymized research on Hong Kong horse-racing prediction, WIN-betting evaluation, rolling-origin model assessment, and timestamped money-flow reconstruction.

## Start here

Read **[START_HERE.md](START_HERE.md)** for the data design, findings, repository map, and reproduction commands.

The repository contains:

- An official-data panel covering five completed Hong Kong racing seasons.
- Fundamental and market-informed Conditional Logit and LightGBM models.
- Leakage-safe chronological feature engineering, calibration, and paired uncertainty intervals.
- Market-offset ridge, Benter pooling and formal tests, causal continuous/pace features, grouped-softmax LightGBM, delta-method wagering controls, and simplex-box microstructure identification.
- An editable anonymized LaTeX report and `.pptd` research presentation.
- A read-only public odds/pool prototype with synthetic examples and validation tests.

## Main research finding

The frozen Combined Logit test result is approximately market-comparable, with paired intervals that do not establish superiority over the market. The later rolling-origin upgrade evaluates three expanding-window folds:

| Outer validation | Market log loss | Combined Logit | Shrinkage | Fold gamma |
|---|---:|---:|---:|---:|
| 2022/23 | 1.987697 | 2.024963 | 1.993745 | 0.259454 |
| 2023/24 | 2.020817 | 2.027578 | 2.020477 | 0.067586 |
| 2024/25 | 1.988741 | 2.002172 | 1.990301 | 0.238490 |

The rolling predictions jointly select **pooled gamma = 0**, so the 2025/26 shrinkage candidate falls back exactly to the calibrated market (log loss **2.032094**). Stable incremental information has not been established. These historical results do not establish future performance or betting executability. The advanced pooled unconstrained Benter fit has alpha = −0.1344 (LRT p = 0.0073), while the nonnegative estimate is zero and the development-fitted out-of-sample DM p-value is 0.7674. Custom grouped-softmax LightGBM attains test log loss **2.031498**, and all 16 Race 5 simplex-box snapshots admit budget-closing projections and a monotone stake reconstruction.

## Quickstart

```bash
cd 02_Analysis_Project
python3 -m pip install -r requirements.txt
python3 scripts/semester2_upgrade.py --bootstrap 5000
python3 -m unittest discover -s tests -v
python3 scripts/privacy_audit.py
```

New upgrade outputs are written only to `results/semester2_upgrade/`. The original analysis, result tables, and model predictions remain the frozen baseline. Only compact derived upgrade tables are committed; large runner-level prediction vectors are not produced by the upgrade driver.

## Public-content privacy

This repository is intentionally **public**. Personal identity, academic administration material, and assistant-directed handover notes are excluded. Compiled PDF/PowerPoint artifacts are not committed; use the editable report and presentation sources to generate clean exports.

Run the privacy audit after editing:

```bash
python3 02_Analysis_Project/scripts/privacy_audit.py
```

Historical returns are uncertain research observations, not financial or betting advice.
