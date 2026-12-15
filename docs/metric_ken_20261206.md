# Metrics in Ken Caldeira’s extreme-departures

Commit `65bdddb`, 6 December 2026. Each metric is computed for the raw departure \(r\) and again for the normalized departure \(z = r/s\). The window weights \(w\) are the 49-day tricube by default.

## Two kinds of number

Some metrics are a value on every day. Others are one number for a whole stretch of days.

**One value per day.** \(\sigma_T\), \(I\), \(\sigma_I\), \(\tau\), the six hottest and coldest window values, and the spell measures. The window is recentered on each day, so the record produces a daily series.

**One number for the whole period.** The mean of \(r^2\), the warm-day mean, the cold-day mean, the warm-day fraction, and the 10th and 90th percentiles. The annual number uses every day from 1960 through July 2022. A seasonal number pools every day of that season across the same years: every December, January, and February day for DJF, and likewise for MAM, JJA, and SON. The first 24 days and the last 24 days of the record are left out, because the 49-day window is incomplete there.

## Departure and normalized departure

The departure is the temperature minus a local baseline. The baseline \(m\) on day \(t\) is the weighted mean of the temperatures in the 49-day window centered on \(t\). Offsets \(s\) run from \(-24\) to \(+24\). The tricube weight is largest on the center day and falls off toward both ends:

\[
w(s) = \left(1 - \left|\frac{s}{h}\right|^3\right)^3, \qquad h = \frac{N+1}{2} = 25.
\]

\[
m(t) = \frac{\sum_s w(s)\, T(t+s)}{\sum_s w(s)}, \qquad r(t) = T(t) - m(t).
\]

\(r\) is how much warmer or colder this day is than the local baseline, in kelvin.

The normalized departure puts that same number in units of the usual size for the calendar date. The seasonal scale \(s\) is the root-mean-square of \(r\) on that month and day, over the whole record. Those 365 values are then smoothed around the year with the same tricube, so 15 July and 16 July stay close. 29 February uses the 28 February slot.

\[
z(t) = \frac{r(t)}{s(d_t)}.
\]

A value of \(z\) near 1 is a departure of ordinary size for that date.

## Spread and persistence

These four numbers are one value per day. \(\bar r\) is the weighted mean of \(r\) inside the same 49-day window.

| Metric | Code | Equation | Unit of \(r\) | Meaning |
|---|---|---|---|---|
| Spread of departures | `sigma_T` | \(\sigma_T = \sqrt{\sum w(r-\bar r)^2 / \sum w}\) | K | How large the swings are inside the window |
| Running sum | `I` | \(I(t) = \sum_{t'\le t} r(t')\) | K·day | Accumulated departure from the start of the record |
| Spread of the running sum | `sigma_I` | same weighted SD, applied to \(I\) | K·day | How far that accumulation wanders inside the window |
| Persistence time | `tau` | \(\tau = \sigma_I / \sigma_T\) | days | How long departures tend to stay on one side of zero |

\(I(t)\) adds \(r\) once per day, with no weights, from the first day of the series through day \(t\). The sum continues through the whole record. It starts again only at the beginning of the series, not at the beginning of each window.

The tricube weights enter when the two standard deviations are taken. \(\sigma_T(t)\) is the weighted standard deviation of the 49 departures around day \(t\). \(\sigma_I(t)\) is that same weighted standard deviation applied to the 49 values of \(I\) around day \(t\).

Inside one window, everything added to \(I\) before the window is the same number on every day. Subtracting the window’s own mean of \(I\) removes it. So \(\sigma_I\) records how \(I\) moves inside those 49 days, which is fixed by the departures inside the window.

\(\tau\) divides the two spreads. A larger \(\tau\) means the departures stay positive, or stay negative, for longer.

## Hottest and coldest days in the window

Each day looks at the 49 departures in the window centered on that day. The days near the center count more than the days at the edge. The result is a daily series: how extreme the surroundings of that day are.

The normalized weights are treated as shares of the window. Their effective count is

\[
n_{\mathrm{eff}} = \frac{(\sum w)^2}{\sum w^2} \approx 35.3
\]

for the 49-day tricube. Rank \(k = 1, 2, 3\) is read at these positions in the weighted list:

| Metric | Code | Position | Unit of \(r\) | Meaning |
|---|---|---|---|---|
| \(k\)-th hottest | `hot1`, `hot2`, `hot3` | \(1 - (k-\tfrac{1}{2})/n_{\mathrm{eff}}\) | K | Warm tail of the window around this day |
| \(k\)-th coldest | `cold1`, `cold2`, `cold3` | \((k-\tfrac{1}{2})/n_{\mathrm{eff}}\) | K | Cold tail of that same window |

The three warm positions are about 98.6%, 95.7%, and 92.9%. The three cold positions are about 1.4%, 4.3%, and 7.1%. With equal weights, those positions would be the \(k\)-th hottest and \(k\)-th coldest of \(n_{\mathrm{eff}}\) days.

The steps for one day:

1. Take the 49 values of \(r\) in the window.
2. Give each one its tricube weight. The center day has weight 1. A day at either end has a weight of about 0.0015.
3. Sort the departures from coldest to hottest.
4. Place each day in the middle of its own weight:

\[
\text{position} = \frac{\text{weight of colder days} + \tfrac{1}{2}\text{ its own weight}}{\text{total weight}}.
\]

5. Read the departure at the position in the table. If the position falls between two days, draw a straight line between those two departures.

A five-day window shows why an extreme day at the edge does not set the result by itself. The middle row is the center day.

| Day | Departure | Weight |
|---|---|---|
| −2 | 1 | 1 |
| −1 | 3 | 2 |
| 0 | 0 | 3 |
| +1 | 2 | 2 |
| +2 | 10 | 1 |

Sorted from cold to hot, the positions are 17% (departure 0), 39% (1), 56% (2), 78% (3), and 94% (10). The 1st-hottest position for these weights is about 88%, between 3 and 10. The interpolated value is about 7.4. The day of \(+10\) sits at the edge and has weight 1 out of 9, so it pulls the percentile only part of the way. The same departure of \(+10\) on the center day would be counted in full.

This is repeated with the window centered on every day.

## Spell containing the day

On a warm day, \(r > 0\), build a second running sum inside the window centered on that day. Multiply each day’s departure by its window weight, scaled so the center day counts as 1, and add those products from the left edge of the window. Call the sum \(C\).

The spell is the run from the last low point of \(C\) before the day to the first high point of \(C\) at or after the day. The run contains the center day. A short dip of the other sign stays inside the run when the days after the dip add more to \(C\) than the dip subtracts. A cold day does the same thing with \(-r\).

Warm-spell values are present only on warm days, so an average of a warm-spell metric is an average over warm days. Cold-spell values are present only on cold days. A 10-day spell is counted on each of its 10 days, so the average duration is the length of the spell a typical warm day belongs to.

| Metric | Code | Equation | Unit of \(r\) | Meaning |
|---|---|---|---|---|
| Spell sum | `warm_sum`, `cold_sum` | \(W = C_{\mathrm{high}} - C_{\mathrm{low}}\) | K·day | Amplitude of the spell. The cold sum is stored as a negative number |
| Weighted run length | `warm_wlen`, `cold_wlen` | sum of the window weights over the days in the spell | days | Main duration. A hotter spell of the same length stays the same length |
| Sum / peak | `warm_dur`, `cold_dur` | \(W / \max x\) inside the spell | days | How many peak-intensity days would add up to the same sum |
| Run length | `warm_len`, `cold_len` | number of days from the low point of \(C\) to the high point | days | Calendar length of the spell |
| Participation ratio | `warm_pr`, `cold_pr` | \((\sum x)^2 / \sum x^2\) over the spell | days | Near the spell length when every day is equally warm; near 1 when one day dominates |

Here \(x\) is the weighted departure, center day scaled to 1. On a flat spell, every day equally warm, the four durations agree with the length of the spell. With the tricube they agree to within about 5% at the far end of a 10-day spell, because the weights fall away from the center.

## Squared departure, warm and cold days, and the two percentiles

These are the quantities that become one number per grid cell on a map. The daily series is defined first. The number on the map is then the ordinary summary of that series over the period: the full record for the annual map, or every day of that season across the record for a seasonal map.

| Metric | Code | Daily value | Unit of \(r\) | The one number for the period |
|---|---|---|---|---|
| Squared departure | `sq` | \(r(t)^2\) | K² | Average of the daily squares |
| Warm-day departure | `warm_mean` | \(r\) on days with \(r > 0\) | K | Average of \(r\) over the warm days |
| Cold-day departure | `cold_mean` | \(r\) on days with \(r < 0\) | K | Average of \(r\) over the cold days |
| Warm-day fraction | `warm_frac` | 1 when \(r > 0\), 0 when \(r < 0\) | — | Share of days that are warm |
| Upper tail | `q90` | — | K | 90th percentile of every day in the period |
| Lower tail | `q10` | — | K | 10th percentile of those same days |

**Squared departure.** If the temperature is \(28^\circ\mathrm{C}\) and the 49-day baseline is \(25^\circ\mathrm{C}\), then \(r = 3\) and the square for that day is \(9\). The next day might have \(r = -1\), so its square is \(1\). Those two numbers stay \(9\) and \(1\). They are not averaged with the surrounding 49 days. The 49-day window was already used to form \(r\). The map shows the ordinary average of the daily squares over the period. A larger average means the days sit farther from their baselines, warm and cold days together.

**Warm-day and cold-day means.** The warm-day mean adds \(r\) on every day with \(r > 0\) and divides by the number of those days. Three warm days of \(1^\circ\mathrm{C}\), \(3^\circ\mathrm{C}\), and \(2^\circ\mathrm{C}\) have a warm-day mean of \(2^\circ\mathrm{C}\). The cold-day mean uses only days with \(r < 0\). Those departures are below zero, so the average is negative. A value of \(-3^\circ\mathrm{C}\) means the cold days were \(3^\circ\mathrm{C}\) below the local baseline on average. A value of \(-4^\circ\mathrm{C}\) means they were colder.

**Warm-day fraction.** This is the fraction of days in the period with \(r > 0\).

**10th and 90th percentiles.** Sort every daily departure in the period, warm and cold together, from coldest to warmest. The 90th percentile is the departure below which 90% of those days fall. The 10th percentile is the departure below which 10% of the days fall. Each is one number for that whole list.

Ten departures, already sorted:

\[
-4,\ -2,\ -1,\ 0,\ 0,\ 1,\ 1,\ 2,\ 3,\ 5.
\]

The 90th percentile is about \(3^\circ\mathrm{C}\), and the 10th percentile is about \(-4^\circ\mathrm{C}\). These two numbers describe the whole list. They are not recomputed inside each 49-day window. The window extremes above are the daily series that does that.

## Units for the normalized departure

For \(z\), replace \(r\) in the same formulas. \(\sigma_T\), the extremes, the means, and the percentiles are then in multiples of \(s\). \(\sigma_I\) and the spell sums are in days. The four spell durations stay in days.
