# Data and methods

We quantified how daily temperature departures from a short local baseline have changed in six annual metrics. At each grid cell, departures were formed with a 31-day locally weighted regression, the metrics were evaluated on calendar years, and the change in each metric was estimated with a Theil–Sen slope and a Mann–Kendall test.

## Daily temperature

Daily mean surface air temperature was taken from the Berkeley Earth 1° product Complete_TAVG_Daily_LatLong1 (Rohde and Hausfather, 2020) for the decades beginning in 1960, 1970, 1980, 1990, 2000, and 2010. Each field stores a daily anomaly and the 1951–1980 climatology. Absolute temperature, in degrees Celsius, is their sum.

The climatology is tabulated on a 365-day year in which the entry following 28 February is 1 March. An anomaly on 29 February was paired with the climatology of 28 February, and 29 February was then discarded. Every complete year used below therefore contains 365 days, including leap years. A year entered the record only when both 1 January and 31 December were present. The decades were concatenated and ordered in time.

A grid cell was retained only when its temperature was finite on every retained day. Every other cell was treated as missing throughout and took no part in the baseline, the departures, the annual metrics, or the trends.

## Departures from a local baseline

The departure on day `t` is the absolute temperature minus a local baseline,

$$
r_t = T_t - L_t.
$$

The baseline was fit directly to absolute temperature at each complete grid cell. We used locally weighted linear regression with a tricube kernel and no robust reweighting (Cleveland, 1979).

The analysis window is 30 days. That length was increased to the next odd number so that the window has a center day, giving a neighborhood of 31 daily observations. For a day in the interior of the record, the window is that day and the 15 days on either side. For a day among the first or last 15 days, the window is the first or last 31 days of the record, so the fit uses only observations inside the series.

Let `d` be the offset, in days, from the target day to an observation in its window, and let `s` be the largest absolute offset in that window. The tricube weight is

$$
w(d) = \left(1 - \left(|d|/s\right)^3\right)^3
$$

when `|d| < s`, and `w(d) = 0` otherwise. The weight is zero at the edge of the neighborhood. In the interior, `s = 15`.

`L_t` is the fitted value of a weighted straight line in the offset `d`, evaluated where `d = 0`. Writing `S_0 = \sum w`, `S_1 = \sum w d`, and `S_2 = \sum w d^2`, the contribution of an observation is

$$
\tilde w = \frac{S_2 w - S_1 w d}{S_0 S_2 - S_1^2}.
$$

`L_t` is the sum of these contributions times the corresponding temperatures. Where the window is symmetric, `S_1 = 0`, and the local line is the tricube kernel normalized to sum to one.

## Annual metrics

The six metrics were calculated from `r_t` in non-overlapping calendar years. The retained years are consecutive and each has 365 days, so each year is one complete block. Within a year the days are indexed by `t = 1, \ldots, n` with `n = 365`. Every standard deviation divides the sum of squared deviations by `n`. A cell that is missing on any day is missing for every metric and every year.

The annual mean departure, in °C, is

$$
\bar r = \frac{1}{n}\sum_{t=1}^{n} r_t.
$$

The standard deviation of the daily departures, in °C, is

$$
s_{\mathrm{daily}} =
\sqrt{\frac{1}{n}\sum_{t=1}^{n}(r_t - \bar r)^2}.
$$

This metric is invariant to the order of days within the year.

Departure persistence was measured from the running sum that begins on the first day of the year,

$$
C_k = \sum_{t=1}^{k} r_t, \qquad k = 1, \ldots, n.
$$

Its standard deviation, in °C days, is

$$
s_{\mathrm{cum}} =
\sqrt{\frac{1}{n}\sum_{k=1}^{n}(C_k - \bar C)^2},
\qquad
\bar C = \frac{1}{n}\sum_{k=1}^{n} C_k.
$$

Because this running sum keeps the annual mean, `s_{\mathrm{cum}}` combines the magnitude of the daily departures, their persistence, and the drift associated with `\bar r`.

The same construction was repeated after the annual mean had been removed,

$$
C'_k = \sum_{t=1}^{k}(r_t - \bar r).
$$

Persistence after removal of the annual mean is the ratio

$$
\frac{s_{C'}}{s_{\mathrm{daily}}}.
$$

The ratio has units of days. It is undefined, and was recorded as missing, when `s_{\mathrm{daily}} = 0`.

The warm tail of the year is the 95th percentile of the daily departures, in °C. For `n` ordered values it is the linearly interpolated value at position `(n - 1) \times 0.95`. In a complete year that position is 345.8.

A warm day is a day with departure greater than 2 °C,

$$
r_t > 2.
$$

The annual metric is the number of such days. The threshold is the same at every grid cell and in every year, and the days need not be consecutive.

## Trend estimation

Each metric supplies one value per year at each grid cell. The trend was estimated only where the metric is finite in every year. Elsewhere the slope and the p-value are missing.

The size of the change is the Theil–Sen slope (Theil, 1950; Sen, 1968). For years `i < j` with metric values `y_i` and `y_j`,

$$
b_{ij} = \frac{y_j - y_i}{\mathrm{year}_j - \mathrm{year}_i}.
$$

The slope per year is the median of all `b_{ij}`. When the number of pairs is even, the median is the mean of the two central values. Reported slopes are this median multiplied by 10, in the units of the metric per decade. A constant series has slope 0.

Whether that change is distinguishable from sampling variation was assessed with a two-sided Mann–Kendall test (Mann, 1945; Kendall, 1975). The score is

$$
S = \sum_{i<j}\mathrm{sign}(y_j - y_i),
$$

and a tie contributes 0. Let `n` be the number of years and let `t_g` be the number of years sharing one tied value, omitting groups of size one. Before any correction for serial correlation,

$$
\mathrm{Var}(S)
=
\frac{1}{18}
\left[
n(n-1)(2n+5)
-
\sum_g t_g(t_g-1)(2t_g+5)
\right].
$$

Year-to-year correlation was included with the Hamed–Rao correction (Hamed and Rao, 1998). The metric was replaced by its ranks, using the average rank inside a tie. With `R_t` the rank in year `t` and `\bar R` the mean rank, the lag-`k` autocorrelation is

$$
\rho_k
=
\frac{
\sum_{t=1}^{n-k}(R_t-\bar R)(R_{t+k}-\bar R)
}{
\sum_{t=1}^{n}(R_t-\bar R)^2
}.
$$

Lag `k` was retained when

$$
|\rho_k| > \frac{z_{1-\alpha/2}}{\sqrt{n}},
$$

with `\alpha = 0.05` and `z_{1-\alpha/2}` the corresponding standard-normal quantile. Every other lag was set to zero. The variance used in the test is `f\,\mathrm{Var}(S)`, where

$$
f
=
1
+
\frac{2}{n(n-1)(n-2)}
\sum_{k=1}^{n-1}
(n-k)(n-k-1)(n-k-2)\,\rho_k.
$$

The continuity-corrected statistic is `(S - 1)/\sqrt{\mathrm{Var}^*(S)}` when `S > 0`, `(S + 1)/\sqrt{\mathrm{Var}^*(S)}` when `S < 0`, and 0 when `S = 0`. The two-sided p-value is

$$
p = \min\left(2\left[1-\Phi(|Z|)\right], 1\right),
$$

where `Z` is that statistic and `\Phi` is the standard-normal distribution function. When the corrected variance is not positive, `p = 1`. A series with no variation was assigned a slope of 0 and `p = 1`. A trend is reported as significant when `p < 0.05`.

## Mapped trends

Each metric was mapped separately on an Equal Earth projection. Color is the Theil–Sen slope per decade. The scale runs from blue through white to red and is centered at zero, so red is an increase and blue is a decrease. The positive limit is the 98th percentile of the absolute slope among finite cells, and the negative limit is its opposite. Cells with `p < 0.05` are stippled. Stippling is independent of the color: a cell is colored by its slope whether or not the trend is significant. Missing cells are blank.

Calculations used Python, with xarray for the gridded fields, NumPy and SciPy for the metrics and tests, and Matplotlib and Cartopy for the maps.

## References

Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. Journal of the American Statistical Association, 74, 829–836.

Hamed, K. H., and Rao, A. R. (1998). A modified Mann–Kendall trend test for autocorrelated data. Journal of Hydrology, 204, 182–196.

Kendall, M. G. (1975). Rank Correlation Methods (4th ed.). Charles Griffin.

Mann, H. B. (1945). Nonparametric tests against trend. Econometrica, 13, 245–259.

Rohde, R. A., and Hausfather, Z. (2020). The Berkeley Earth land/ocean temperature record. Earth System Science Data, 12, 3469–3479.

Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. Journal of the American Statistical Association, 63, 1379–1389.

Theil, H. (1950). A rank-invariant method of linear and polynomial regression analysis. Proceedings of the Koninklijke Nederlandse Akademie van Wetenschappen, 53, 386–392, 521–525, 1397–1412.
