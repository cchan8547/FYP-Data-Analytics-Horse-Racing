# Sha Tin Race 5 live-market validation — 29 November 2026

## Scope and conclusion

This is the first active-raceday validation of the read-only WIN market-implied money-flow prototype. It covers Sha Tin Race 5, scheduled for 15:05 Hong Kong time. The collector used public responses only; no login, account, betting, credential, or access-control bypass was involved.

**Operational collection and fixed-cutoff reconstruction are complete, and Race 5 displayed WIN-odds field identity is validated.** All ten raw `oddsValue` entries at the first observed `STOP_SELL` state match the official results page’s **Win Odds** column numerically. The HKJC page was initially labelled **“Unofficial Dividends”**; a later capture at 07:22:20.547Z no longer carried that label and showed the same dividend and Win Odds. Both versions are preserved. Displayed odds remain an approximation to the exact dividend-per-unit return, and the global `ODDS_CONVENTION_UNVERIFIED` warning remains the default for other, unvalidated races.

No result, dividend, or post-scheduled-start observation is used by the fixed-cutoff analysis. These data do not establish predictive improvement, betting profitability, ticket transactions, bettor behaviour, or “smart money”.

## 1. Evidence layers

| Layer | Files | Purpose and status |
|---|---|---|
| Official schedule | `race_schedule.json` | Eleven scheduled Sha Tin race times; scheduled starts are not asserted actual off times. |
| Official race card | `racecard_r5_raw.html`, `racecard_r5_browser_text.txt`, `racecard_r5_browser.png` | Confirms the Race 5 runner-number mapping, including runner 9, JUMBO TREASURE. |
| Raw fixed-cutoff observations | `race_5_raw.jsonl`, `race_5_raw_extraction_metadata.json` | Sixteen unchanged public GraphQL records from 06:48:53.813Z to 07:05:54.407Z. The extraction metadata records the source byte snapshot and hashes. |
| Raw selling-state transition | `race_5_final_validation_raw.jsonl` | Eight unchanged records from scheduled T0 through two observed `STOP_SELL` states; used only for post-cutoff validation. |
| Official results-page captures | `race_5_results_unofficial_*`, `race_5_results_raw.html`, `race_5_results_browser_text.txt`, `race_5_results_browser.png` | HKJC Race 5 result and WIN dividend. The initial files preserve the “Unofficial Dividends” state; the final files preserve the later page without that label. The dividend was unchanged. |
| Derived fixed-cutoff estimates | `race_5_analysis/` | Reproducible T-15, T-10, T-5, T-1 and scheduled-T0 calculations using only observations available at each cutoff. |
| Derived post-race comparison | `race_5_dividend_validation.json` | Machine-readable comparison, evidence hashes and interpretation limits; never an input to the fixed-cutoff estimates. |
| Synthetic examples | `../../examples/`, `../../example_output/`, `../../tests/` | Software tests only. No synthetic record is present in the live evidence or empirical estimates above. |

SHA-256 values and byte counts for the principal evidence files are stored in `race_5_dividend_validation.json`; the cutoff input hash is also stored independently in `race_5_analysis/analysis_metadata.json`.

## 2. Fixed pre-race cutoff findings

The analyzer selects the latest observation timestamped no later than each target and rejects observations more than 120 seconds old. All five requested cutoffs were present.

| Cutoff relative to scheduled 15:05 | Observation (UTC) | Observation lag | Pool investment (HK$) | Source-time gap | Pool-closure error |
|---|---|---:|---:|---:|---:|
| T-15 | 06:48:53.813 | 66.187 s | 4,816,135 | 0.000 s | +1.5376% |
| T-10 | 06:54:32.333 | 27.667 s | 5,248,385 | 35.993 s | +2.1179% |
| T-5 | 06:59:04.068 | 55.932 s | 5,776,828 | 24.006 s | +1.5696% |
| T-1 | 07:03:38.403 | 21.597 s | 7,016,543 | 0.000 s | +1.7134% |
| Scheduled T0 | 07:04:46.729 | 13.271 s | 7,751,105 | 0.000 s | +1.4164% |

From T-15 to scheduled T0, observed pool investment increased by **HK$2,934,970 (+60.9404%)**. Every runner’s estimated stake increased as the pool grew, but stake shares moved in different directions. This is why stake change must be interpreted together with stake-share change.

The five selected cutoff comparisons contain no negative runner-level implied-stake interval. This is not a claim that negative estimates never occurred: minute-level collector records retain their negative-flow and synchronization warnings. No warning was removed to make the cutoff summary look cleaner.

## 3. Scheduled T0 is not the observed market close

Public responses continued to report `START_SELL` after the scheduled 15:05 start.

| Observation (HKT) | Status | Sell status | Pool investment (HK$) |
|---|---|---|---:|
| 15:04:46 | `START_SELL` | `START_SELL` | 7,751,105 |
| 15:05:54 | `START_SELL` | `START_SELL` | 8,594,759 |
| 15:07:01 | `START_SELL` | `START_SELL` | 9,660,561 |
| 15:08:08 | `START_SELL` | `START_SELL` | 10,466,886 |
| 15:09:16 | `START_SELL` | `START_SELL` | 11,395,470 |
| 15:10:24 | `START_SELL` | `START_SELL` | 20,646,268 |
| 15:11:33 | `CLOSED` | `STOP_SELL` | 22,344,300 |
| 15:12:41 | `CLOSED` | `STOP_SELL` | 22,344,300 |

The first observed closed state had HK$14,593,195 more investment than the scheduled-T0 observation (+188.27% relative to scheduled T0). Therefore:

- scheduled T0 is a **fixed model-feature cutoff**, not the final market state;
- the first observed `STOP_SELL` response is an observation of the public feed, not independently certified official final pool investment;
- the final transition file must not be substituted into the no-lookahead cutoff analysis.

## 4. Official Win Odds and dividend comparison

The final HKJC results-page capture includes a **Win Odds** column. At the first observed `STOP_SELL` state (07:11:33.035Z; source update 15:11:15.557 HKT), every raw runner value matches that official column numerically:

| Runner | Raw `oddsValue` | Official Win Odds | Numeric match |
|---:|---:|---:|:---:|
| 1 | 8.0 | 8 | Yes |
| 2 | 50 | 50 | Yes |
| 3 | 10 | 10 | Yes |
| 4 | 3.9 | 3.9 | Yes |
| 5 | 15 | 15 | Yes |
| 6 | 15 | 15 | Yes |
| 7 | 42 | 42 | Yes |
| 8 | 5.5 | 5.5 | Yes |
| 9 | 11 | 11 | Yes |
| 10 | 3.4 | 3.4 | Yes |

This independently validates `oddsValue` as the **official displayed WIN odds for this race**, rather than merely inferring its scale from pool closure. The same official page identified runner **9 — JUMBO TREASURE** as the winner and displayed a WIN dividend of **HK$112.50 per HK$10**. The amount was identical in the initial “Unofficial Dividends” capture and the later capture without that label.

```text
Dividend-implied gross decimal return = 112.50 / 10 = 11.25
Official displayed Win Odds           = 11.00
Raw GraphQL oddsValue                 = 11.00
Displayed odds minus dividend return  = -0.25 (-2.22% of 11.25)

Stake from displayed odds             = 0.825 × 22,344,300 / 11.00
                                      = HK$1,675,822.50
Stake from dividend-implied return    = 0.825 × 22,344,300 / 11.25
                                      = HK$1,638,582.00
```

The official page itself displays both 11 and HK$112.50. Their difference is therefore **not a GraphQL field mismatch**. It shows why displayed Win Odds must be treated as an approximation when reconstructing stakes, rather than as an exact `dividend / 10` value. The observed closed state also had a +1.0953% pool-closure residual. Neither the dividend nor the dividend-implied return was available at the earlier model cutoffs.

Accordingly, `race_5_dividend_validation.json` records `RACE_SPECIFIC_DISPLAYED_WIN_ODDS_MATCHED_ALL_10_RUNNERS`; it does not globally validate other races or claim an exact dividend relationship. The frozen cutoff CSVs retain their original warning as an audit trail, while this later race-specific validation is stored separately rather than silently rewriting earlier artifacts.

## 5. Interpretation and next validation steps

1. Preserve the existing `ODDS_CONVENTION_UNVERIFIED` warning in general live processing. A race-specific comparison does not justify suppressing it elsewhere.
2. Repeat the comparison over additional races, preserving the results-page status and checking that the dividend remains unchanged after any “Unofficial Dividends” label is removed.
3. Where technically and publicly available, capture an independently timestamped official odds display near market close to distinguish display precision from feed-update timing.
4. Retain source-time mismatches, stale-source warnings, negative implied flows and pool-closure residuals as diagnostics. None is direct evidence of withdrawals, ticket counts or informed bettors.
5. Runner 9’s eventual win must not be used for a post-hoc “money-flow success” story. Any predictive test requires chronologically frozen features, a fixed market baseline at the same cutoff, and evaluation on genuinely new races.
6. Do not add these variables to the frozen historical model or claim improved prediction or WIN-betting returns without that later chronological evaluation.
