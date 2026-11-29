# Timestamped WIN market-implied money-flow analysis

**Status:** COMPLETE_REQUESTED_CUTOFFS  
**Generated:** 2026-11-29T07:27:11.061Z  
**Interpretation:** Market-implied stake allocations reconstructed from WIN odds and pool investment; not ticket-level transactions, bettor identities, bet counts, or evidence of 'smart money'.

Official schedule source: https://racingnews.hkjc.com/english/2026/11/23/race-times-sunday-29-november-2026/

Cutoffs use only the latest raw observation timestamped no later than each target. The maximum permitted observation age is 120 seconds. No final dividend or post-race information is used.

## Race 5

Scheduled start: 2026-11-29T15:05:00+08:00. Selected cutoffs: T-15, T-10, T-5, T-1, T-0.

Pool investment changed from HK$4,816,135 at T-15 to HK$7,751,105 at T-0 (HK$2,934,970; +60.94%).

Runner movement below compares the first and last selected cutoffs. Negative values are retained as approximation diagnostics.

| Runner | Odds first → last | Implied stake first → last | Implied stake change | Share change (pp) |
|---:|---:|---:|---:|---:|
| 6 | 12 → 10 | HK$331,109 → HK$639,466 | HK$308,357 | +1.375 |
| 10 | 5.4 → 5 | HK$735,798 → HK$1,278,932 | HK$543,134 | +1.222 |
| 8 | 3.9 → 3.7 | HK$1,018,798 → HK$1,728,287 | HK$709,489 | +1.143 |
| 9 | 18 → 16 | HK$220,740 → HK$399,666 | HK$178,927 | +0.573 |
| 3 | 11 → 11 | HK$361,210 → HK$581,333 | HK$220,123 | +0.000 |
| 5 | 13 → 13 | HK$305,639 → HK$491,897 | HK$186,258 | +0.000 |
| 7 | 21 → 21 | HK$189,205 → HK$304,508 | HK$115,302 | +0.000 |
| 2 | 24 → 25 | HK$165,555 → HK$255,786 | HK$90,232 | -0.137 |
| 4 | 6.7 → 7.3 | HK$593,032 → HK$875,981 | HK$282,949 | -1.012 |
| 1 | 4.1 → 4.9 | HK$969,100 → HK$1,305,033 | HK$335,933 | -3.285 |

Last-snapshot pool-closure relative error: +1.42%.

## Required interpretation limits

- Scheduled starts are used for fixed cutoffs; they are not asserted actual off times.
- Odds/dividend rounding, withdrawals, refunds, stale observations and timestamp mismatch can distort estimates.
- Negative implied flow is retained and must not automatically be interpreted as money leaving a runner.
- The default live-data warning ODDS_CONVENTION_UNVERIFIED remains unless independently resolved.
- These outputs do not establish predictive improvement or betting profitability.
