# Data Analytics for Horse Racing

Public, anonymized research on Hong Kong horse-racing prediction, WIN-betting evaluation, and timestamped money-flow reconstruction.

## Start here

Read **[START_HERE.md](START_HERE.md)** for the data design, findings, repository map, and reproduction commands.

This branch contains the frozen research baseline:

- An official-data panel covering five completed Hong Kong racing seasons.
- Fundamental and market-informed Conditional Logit and LightGBM models.
- Leakage-safe chronological feature engineering, calibration, and paired uncertainty intervals.
- An editable anonymized LaTeX report and 14-slide `.pptd` research presentation.
- A read-only public odds/pool prototype with synthetic examples and validation tests.

## Main research finding

The Combined Logit test result is approximately market-comparable, with paired intervals that do not establish superiority over the market. The small positive value-betting ROI has a wide meeting-cluster interval and does not establish robust profitability. Final archived odds also do not establish that the simulated prices were executable.

## Quickstart

```bash
cd 02_Analysis_Project
python3 -m pip install -r requirements.txt
python3 scripts/analyze.py
python3 scripts/make_figures.py
python3 -m unittest discover -s tests -v
python3 scripts/privacy_audit.py
```

`analyze.py` uses a fixed seed and overwrites derived baseline outputs when rerun. Preserve a copy if you need the delivered result files unchanged.

## Research upgrade in review

Rolling-origin evaluation and market-anchored shrinkage are developed separately in [pull request #1](https://github.com/cchan8547/FYP-Data-Analytics-Horse-Racing/pull/1). They are not represented as merged baseline results on this branch.

## Public-content privacy

This repository is intentionally **public**. Personal identity, academic administration material, and assistant-directed handover notes are excluded. Compiled PDF/PowerPoint artifacts are not committed; use the editable report and presentation sources to generate clean exports.

Run the privacy audit after editing:

```bash
python3 02_Analysis_Project/scripts/privacy_audit.py
```

Historical returns are uncertain research observations, not financial or betting advice.
