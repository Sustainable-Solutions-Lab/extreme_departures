# Metrics in Ken Caldeira’s extreme-departures

Commit `71a6bf6`, 7 December 2026. Each stored metric is computed for the raw departure \(r\) and again for the normalized departure \(z = r/s\). The window weights \(w\) are the 49-day tricube by default.

The same-sign duration is the main spell length, and the same-sign degree-days are the intensity of that same run. The spell sum is still reported, as the amplitude of the bridged run. The four bridged durations are the secondary comparisons. The spread, persistence, and window extremes are diagnostics: they are drawn at the test sites and in the earlier yearly maps, and they are not in the current land-grid regression. The last table is in that regression.

The magnitude row in the choice table is `warm_dd / warm_sign` and `cold_dd / cold_sign`. It is not a stored field.

## Spread and persistence

One value per day. \(\bar r\) is the weighted mean of \(r\) inside the same window.

| Metric | Code | Equation | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| Spread of departures | `sigma_T` | \(\sigma_T = \sqrt{\sum w(r-\bar r)^2 / \sum w}\) | K | Diagnostic | How large the swings are inside the window |
| Running sum | `I` | \(I(t) = \sum_{t'\le t} r(t')\) | K·day | Intermediate | Accumulated departure from the start of the record. \(\sigma_I\) is taken from this |
| Spread of the running sum | `sigma_I` | same weighted SD, applied to \(I\) | K·day | Diagnostic | How far that accumulation wanders inside the window |
| Persistence time | `tau` | \(\tau = \sigma_I / \sigma_T\) | days | Diagnostic | How long departures tend to stay on one side of zero |

## Hottest and coldest days in the window

\(n_{\mathrm{eff}} = (\sum w)^2 / \sum w^2 \approx 35.3\). Rank \(k = 1, 2, 3\).

| Metric | Code | Position | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| \(k\)-th hottest | `hot1`, `hot2`, `hot3` | \(1 - (k-\tfrac{1}{2})/n_{\mathrm{eff}}\) | K | Diagnostic | Warm tail of the window around this day |
| \(k\)-th coldest | `cold1`, `cold2`, `cold3` | \((k-\tfrac{1}{2})/n_{\mathrm{eff}}\) | K | Diagnostic | Cold tail of that same window |

## Spell containing the day

On a warm day, the same-sign run is the consecutive warm days that contain that day, inside the window, each counted by its window weight. A cold day uses the consecutive cold days. The bridged run is built from the weighted cumulative sum \(C\) and can cross a short interruption. \(x\) is the weighted departure, with the center day scaled to 1.

| Metric | Code | Equation | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| Same-sign duration | `warm_sign`, `cold_sign` | sum of window weights over the consecutive same-sign days | days | Main | Length of the consecutive warm days, or cold days, that contain this day |
| Same-sign degree-days | `warm_dd`, `cold_dd` | sum of weighted departures over those same days | K·day | Main | That length times the average intensity of the same run. The cold value is negative |
| Spell sum | `warm_sum`, `cold_sum` | \(W = C_{\mathrm{high}} - C_{\mathrm{low}}\) | K·day | Kept | Amplitude of the bridged run, which can cross a short interruption. The cold sum is negative |
| Weighted run length | `warm_wlen`, `cold_wlen` | sum of window weights over the bridged run | days | Secondary | The previous main duration. It barely lengthens when the true spell gets longer |
| Sum / peak | `warm_dur`, `cold_dur` | \(W / \max x\) inside the bridged run | days | Secondary | How many peak-intensity days would add up to the same sum |
| Run length | `warm_len`, `cold_len` | number of days from the low point of \(C\) to the high point | days | Secondary | Calendar length of the bridged run |
| Participation ratio | `warm_pr`, `cold_pr` | \((\sum x)^2 / \sum x^2\) over the bridged run | days | Secondary | Near the spell length when every day is equally warm; near 1 when one day dominates |

## Squared departure, warm and cold days, and the two percentiles

| Metric | Code | Daily value | Unit of \(r\) | Role | The one number for the period |
|---|---|---|---|---|---|
| Squared departure | `sq` | \(r(t)^2\) | K² | Main | Average of the daily squares |
| Warm-day departure | `warm_mean` | \(r\) on days with \(r > 0\) | K | Main | Average of \(r\) over the warm days |
| Cold-day departure | `cold_mean` | \(r\) on days with \(r < 0\) | K | Main | Average of \(r\) over the cold days |
| Warm-day fraction | `warm_frac` | 1 when \(r > 0\), 0 when \(r < 0\) | — | Main | Share of days that are warm |
| Upper tail | `q90` | — | K | Main | 90th percentile of every day in the period |
| Lower tail | `q10` | — | K | Main | 10th percentile of those same days |

## Which to use

Use the same-sign pair. Those two numbers are the length and the length times the intensity of one run. The spell sum \(W\) is the same kind of product over the bridged run, so it should not be paired with the same-sign duration.

| Goal | Warm | Cold | What it is |
|---|---|---|---|
| Length | `warm_sign` | `cold_sign` | How many consecutive same-sign days, counted by the window weights |
| Magnitude and length together | `warm_dd` | `cold_dd` | Those same days added up: duration times their average weighted departure |
| Magnitude | `warm_dd / warm_sign` | `cold_dd / cold_sign` | The average weighted departure over that run. Not a stored field |

`warm_mean` and `cold_mean` are a different magnitude: the departure on the warm or cold days themselves, not the average over the whole run.
