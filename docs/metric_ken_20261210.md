# Metrics in Ken Caldeira’s extreme-departures

Commit `41fe104`, 9 December 2026. The current land-grid regression uses the raw departure \(r\) only. The window weights \(w\) are the 49-day tricube, with the center day scaled to 1. Duration, degree-days, and the departure on the day are one value on each warm day, or each cold day, and are missing on days of the other sign. The window-weighted fraction \(f\) is one value on every day with data. The excess fraction is \(2f - 1\), also one value on every day with data.

The regression in `scripts/regress_grid.py` uses the duration, the degree-days, the departure on the day, and the excess fraction. The window-weighted fraction \(f\) is still calculated. The run mean is calculated and left out of that regression.

| Metric | Code | Equation | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| Same-sign duration | `warm_sign`, `cold_sign` | sum of window weights over the consecutive same-sign days that contain this day | days | Main | Length of the consecutive warm days, or cold days, that contain this day |
| Same-sign degree-days | `warm_dd`, `cold_dd` | sum of weighted departures over those same days | K·day | Main | That length times the average intensity of the same run. The cold value is negative |
| Departure on the day | `warm_day`, `cold_day` | \(r\) on that day | K | Main | How far this day itself sits from the 49-day baseline. The cold value is negative |
| Window-weighted fraction | `warm_frac`, `cold_frac` | sum of window weights on warm (cold) days, divided by the sum of weights on days with data | fraction | Computed | Share of the window that is warm, or cold. Defined on every day with data. Below 0.5, warm days are rarer and on average larger. Where no day is exactly zero, the cold fraction is 1 minus the warm fraction. The regression uses \(2f - 1\) made from `warm_frac` |
| Excess fraction of warm days | `warm_excess` | \((f - 1/2)/(1/2) = 2f - 1\), with \(f\) the window-weighted warm fraction | \((f - 1/2)/(1/2)\) | Main | Warm share minus cold share, from −1 to +1, on every day with data. Positive means more warm days than cold. The slope is twice the slope of \(f\), with the same \(p\)-values. There is no cold series |
| Run mean | `warm_int`, `cold_int` | `warm_dd / warm_sign`, `cold_dd / cold_sign` | K | Computed, unused | The average weighted departure over that run. Averaged over days, this matches the departure on the day |

## Which to use

| Goal | Warm | Cold | What it is |
|---|---|---|---|
| Length | `warm_sign` | `cold_sign` | How many consecutive same-sign days, counted by the window weights |
| Magnitude and length together | `warm_dd` | `cold_dd` | Those same days added up |
| Magnitude | `warm_day` | `cold_day` | The departure on that day |
| Asymmetry | `warm_excess` | | Warm share minus cold share. Cold is the negative of this series |

## Still calculated, not in the current regression

These remain in `day_spells`, `departure_stats`, and the earlier scripts. The normalized departure \(z = r/s\) is no longer part of the grid run. Roles are relative to `regress_grid.py` as of `41fe104`.

### Spread and persistence

One value per day. \(\bar r\) is the weighted mean of \(r\) inside the same window.

| Metric | Code | Equation | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| Spread of departures | `sigma_T` | \(\sigma_T = \sqrt{\sum w(r-\bar r)^2 / \sum w}\) | K | Diagnostic | How large the swings are inside the window |
| Running sum | `I` | \(I(t) = \sum_{t'\le t} r(t')\) | K·day | Intermediate | Accumulated departure from the start of the record. \(\sigma_I\) is taken from this |
| Spread of the running sum | `sigma_I` | same weighted SD, applied to \(I\) | K·day | Diagnostic | How far that accumulation wanders inside the window |
| Persistence time | `tau` | \(\tau = \sigma_I / \sigma_T\) | days | Diagnostic | How long departures tend to stay on one side of zero |

### Hottest and coldest days in the window

\(n_{\mathrm{eff}} = (\sum w)^2 / \sum w^2 \approx 35.3\). Rank \(k = 1, 2, 3\).

| Metric | Code | Position | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| \(k\)-th hottest | `hot1`, `hot2`, `hot3` | \(1 - (k-\tfrac{1}{2})/n_{\mathrm{eff}}\) | K | Diagnostic | Warm tail of the window around this day |
| \(k\)-th coldest | `cold1`, `cold2`, `cold3` | \((k-\tfrac{1}{2})/n_{\mathrm{eff}}\) | K | Diagnostic | Cold tail of that same window |

### Bridged spell containing the day

The bridged run is built from the weighted cumulative sum \(C\) and can cross a short interruption. \(x\) is the weighted departure, with the center day scaled to 1. The same-sign duration and degree-days in the first table are the ones now used. Their bridged replacements are below.

| Metric | Code | Equation | Unit of \(r\) | Role | Meaning |
|---|---|---|---|---|---|
| Spell sum | `warm_sum`, `cold_sum` | \(W = C_{\mathrm{high}} - C_{\mathrm{low}}\) | K·day | Dropped | Amplitude of the bridged run. The cold sum is negative |
| Weighted run length | `warm_wlen`, `cold_wlen` | sum of window weights over the bridged run | days | Dropped | An earlier main duration. It barely lengthens when the true spell gets longer |
| Sum / peak | `warm_dur`, `cold_dur` | \(W / \max x\) inside the bridged run | days | Dropped | How many peak-intensity days would add up to the same sum |
| Run length | `warm_len`, `cold_len` | number of days from the low point of \(C\) to the high point | days | Dropped | Calendar length of the bridged run |
| Participation ratio | `warm_pr`, `cold_pr` | \((\sum x)^2 / \sum x^2\) over the bridged run | days | Dropped | Near the spell length when every day is equally warm; near 1 when one day dominates |

### Squared departure, warm-day fraction, and the two percentiles

`warm_day` and `cold_day` in the first table are the daily values that `warm_mean` and `cold_mean` used to average. The `warm_frac` row here is the earlier 0/1 indicator on the day itself. The regression uses `warm_excess`, \(2f - 1\), made from the window-weighted fraction in the first table.

| Metric | Code | Daily value | Unit of \(r\) | Role | The one number for the period |
|---|---|---|---|---|---|
| Squared departure | `sq` | \(r(t)^2\) | K² | Dropped | Average of the daily squares |
| Warm-day departure | `warm_mean` | \(r\) on days with \(r > 0\) | K | Dropped | Average of \(r\) over the warm days |
| Cold-day departure | `cold_mean` | \(r\) on days with \(r < 0\) | K | Dropped | Average of \(r\) over the cold days |
| Warm-day fraction | `warm_frac` | 1 when \(r > 0\), 0 when \(r < 0\) | — | Dropped | The earlier day indicator: 1 on a warm day and 0 on a cold day. The grid run uses `warm_excess` in the first table, made from the window-weighted `warm_frac` |
| Upper tail | `q90` | — | K | Dropped | 90th percentile of every day in the period |
| Lower tail | `q10` | — | K | Dropped | 10th percentile of those same days |
