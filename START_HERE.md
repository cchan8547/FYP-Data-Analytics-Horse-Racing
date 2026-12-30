# Data Analytics for Horse Racing — Public Project Guide

- **Repository visibility:** Public
- **Research scope:** Hong Kong horse-racing probability prediction, WIN-betting evaluation, rolling-origin model assessment, and timestamped money-flow research
- **Public edition:** Personal identity, academic administration material, and assistant-directed handover notes have been removed. Research methods, empirical results, source provenance, and reproducible code are retained.

## Repository map

| Path | Contents |
|---|---|
| `02_Analysis_Project/` | Official-data panel, collection and analysis scripts, result tables, figures, tests, and the rolling-origin upgrade. |
| `02_Analysis_Project/report/` | Split LaTeX source and bibliography for the anonymized public research report. |
| `03_Presentation/` | Editable public `.pptd` presentation, page sources, and chart assets. The deck includes twelve main slides and five evidence slides. |
| `04_Money_Flow_Prototype/` | Read-only public odds/pool collector, offline processing, synthetic example, validation evidence, and tests. |
| `FILE_MANIFEST.csv` | File sizes and SHA-256 hashes for integrity verification. |

Compiled PDF and PowerPoint files are not stored in the public repository. This prevents stale identity fields and document metadata from being republished. The canonical report and presentation sources remain editable and reproducible.

## Research design

The historical analysis uses official Hong Kong Jockey Club fixture and local-results pages. The collection snapshot retrieved on 19 November 2026 covers five completed seasons, 444 meetings, 4,214 official races, and 51,553 result rows, with zero collection errors. The incomplete 2026/27 season is excluded.

| Split | Seasons | Races | Runners |
|---|---|---:|---:|
| Training | 2021/22–2023/24 | 2,498 | 29,967 |
| Validation/calibration | 2024/25 | 847 | 10,341 |
| Untouched test | 2025/26 | 862 | 10,760 |

The single-winner modeling sample contains 4,207 races and 51,068 starters at 440 meetings. Withdrawn WV/WX rows are removed before field-size and market calculations, and seven dead-heat races are excluded from the frozen single-winner likelihood. The upgraded fractional likelihood restores all 4,214 starter races without altering the matched benchmark.

The main trained candidate is **Combined Conditional Logit**. Within-race softmax converts runner scores into probabilities summing to one per race. Fundamental models exclude odds; combined models add market information. Entity–race histories are chronologically shifted to prevent same-race leakage, and temperature scaling is fitted on validation predictions only.

## Frozen baseline findings

| Model | Test log loss | Test top-one strike rate |
|---|---:|---:|
| Uniform | 2.516217 | 11.9490% |
| Market | 2.032094 | 28.6543% |
| Fundamental Logit | 2.247077 | 22.8538% |
| Fundamental LightGBM | 2.246129 | 23.4339% |
| Combined Logit | **2.031766** | **29.3503%** |
| Combined LightGBM | 2.046935 | 28.5383% |

Combined Logit is approximately market-comparable in the test sample, but its paired intervals against the market all include zero. It is not demonstrated to be superior to the market.

The simulated value rule uses expected value `p × decimal_odds − 1`, a threshold above 0.05, an odds cap of 30, at most one selection per race, and a flat HK$10 stake. The Combined Logit rule records 127 bets, HK$91 profit, and ROI +7.17%, with a 95% ROI interval of [−49.56%, +77.19%]. This small, highly uncertain sample does not establish robust profitability. Threshold-grid exploration is exploratory, not a prespecified betting rule.

## Rolling-origin and market-shrinkage upgrade

`02_Analysis_Project/scripts/semester2_upgrade.py` adds three expanding-window evaluations with chronological inner validation. The shrinkage candidate is:

```text
softmax(log(q) + gamma × (log(p) − log(q)))
```

Here `q` is the calibrated market probability, `p` is the calibrated Combined Logit probability, and `gamma` lies in `[0, 1]`. The pooled weight is fitted only on rolling out-of-sample predictions through 2024/25.

| Outer validation | Market log loss | Combined Logit | Shrinkage | Fold gamma |
|---|---:|---:|---:|---:|
| 2022/23 | 1.987697 | 2.024963 | 1.993745 | 0.259454 |
| 2023/24 | 2.020817 | 2.027578 | 2.020477 | 0.067586 |
| 2024/25 | 1.988741 | 2.002172 | 1.990301 | 0.238490 |

The rolling predictions jointly select **pooled gamma = 0**. The 2025/26 shrinkage candidate therefore falls back exactly to the calibrated market. Stable incremental information has not been established. This is historical hold-out evidence rather than a confirmed future result, and final archived odds do not establish betting executability.

## Advanced mathematical upgrade

The complete driver also implements market-offset ridge, chronological multi-block Benter pools, fractional dead-heat targets, causal continuous/pace features with standard Tikhonov ridge and domain orthogonalization, custom grouped-softmax LightGBM, delta-method standard errors, LCB/fractional-Kelly wagering controls, and simplex-box live-stake identification. The frozen raw data and baseline result files are read-only inputs.

| Advanced result | Verified value |
|---|---:|
| Large-penalty market-calibration error | 6.12 × 10⁻⁷ |
| Pooled unconstrained alpha / LRT p-value | −0.1344 / 0.0073 |
| Pooled nonnegative alpha / out-of-sample DM p-value | 0 / 0.7674 |
| Custom race-softmax LightGBM test log loss | 2.031498 |
| Unwhitened design condition number / maximum VIF | 14.371919 / 15.217163 |
| Race 5 feasible snapshots | 16 / 16 |
| Race 5 naive closure residual range | +0.9821% to +2.1179% |

The pooled LRT and robust score findings concern a negative unconstrained coefficient, not beneficial positive incremental information. DM uses only development-fitted out-of-sample Market-Offset Ridge and calibrated-market predictions. Uncertainty-aware fundamental wagering loses about 35–44%; the market-offset model places only two unshrunk bets at edge 0.05 and none under higher uncertainty multipliers. Compact outputs are under `02_Analysis_Project/results/semester2_upgrade/`.

## Money-flow extension

The read-only prototype uses public WIN-odds and WIN-pool queries. It supports offline processing, restart recovery, raw audit snapshots, normalized outputs, and fixed pre-race cutoffs. The legacy point estimate (an upper bound under the displayed-odds floor-truncation model) is:

```text
implied_stake       = 0.825 × pool_investment / decimal_odds
implied_stake_share = implied_stake / pool_investment
implied_stake_flow  = current implied_stake − previous implied_stake
```

These are market-implied allocations, not ticket-level transactions or evidence of “smart money.” `polytope_bounds.py` intersects the analytical odds-inversion boxes with the pool simplex, computes Euclidean and KL projections, and tests monotone cumulative-stake feasibility. All 16 Race 5 snapshots are feasible with positive naive residuals explained by floor truncation. Synthetic examples remain visibly labeled, and single-race validation is not predictive evidence.

## Reproduce

### Baseline and upgrade analysis

```bash
cd 02_Analysis_Project
python3 -m pip install -r requirements.txt
python3 scripts/analyze.py
python3 scripts/make_figures.py
python3 scripts/semester2_upgrade.py --bootstrap 5000
python3 scripts/make_upgrade_figures.py
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s ../04_Money_Flow_Prototype/tests -v
```

`analyze.py` uses fixed seed `20261119` and overwrites derived baseline outputs when rerun. The upgrade writes only to `results/semester2_upgrade/` and checks reproduction of the frozen Combined Logit test predictions before accepting new results. The driver writes compact derived tables only and does not generate large runner-level upgrade prediction CSVs.

### Build the public report

```bash
cd 02_Analysis_Project/report
tectonic -X compile main.tex
```

The report source uses the figures in `02_Analysis_Project/figures/` and the bibliography in `02_Analysis_Project/report/references.bib`.

### Money-flow tests and synthetic demonstration

```bash
cd 04_Money_Flow_Prototype
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 hkjc_money_flow.py demo --output-dir my_demo
```

### Public-content privacy audit

```bash
python3 02_Analysis_Project/scripts/privacy_audit.py
```

The audit checks filenames, text sources, and Office XML for personal identifiers, academic administration details, and stale handover instructions. It does not change repository visibility. This project is for research use, not financial or betting advice.
