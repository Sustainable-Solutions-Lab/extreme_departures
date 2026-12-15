# Metrics in Ken Caldeira's extreme-departures

Commit `41fe104`, 9 December 2026, re-checked against the code on 13 December 2026. The checks were against these files:
- `departures/stats.py`
- `departures/kernel.py`
- `scripts/regress_grid.py`
- `scripts/regress_points.py`
- `scripts/permute_grid.py`
- `scripts/test_size.py`

Every row in the last column compares three things: the old doc (`metric_ken_20261210.md`), Ken's code, and this doc. A verdict says whether the old doc was right.

**What the current land-grid regression (`scripts/regress_grid.py`) uses:**
- It uses the raw departure \(r = T - m\), where \(m\) is the window-weighted moving mean of absolute \(T\).
- The window is the 49-day tricube with \(h = (N+1)/2 = 25\).
- The run measures scale the weights so that the center day is 1.
- A 31-day boxcar (`--shape boxcar --width 31`) is the alternative, and it gives nearly the same results.

**Which days each measure covers:**
- Duration, degree-days and the departure on the day have one value on each warm day (\(r > 0\)) or each cold day (\(r < 0\)).
- They are missing on days of the other sign and on days with \(r = 0\) exactly.
- The window-weighted fraction \(f\) and the excess fraction \(2f - 1\) are defined on every day with data.
- The first and last 24 days of the record are left out of every regression.

**What is regressed:**
- `regress_grid.py` regresses the duration, the degree-days, the departure on the day and the excess fraction on daily \(G\).
- \(f\) and the run mean are calculated but not regressed.

| Metric | Code | Equation | Unit | Role | Meaning | What changed, and why (old doc vs Ken's code) |
|---|---|---|---|---|---|---|
| Same-sign duration | `warm_sign`, `cold_sign` | sum of center-scaled window weights over the consecutive same-sign days that contain this day, inside the window | days | Main | Length of the consecutive warm days, or cold days, that contain this day | **Old doc:** "sum of window weights over the consecutive same-sign days".<br>**Ken's code** (`stats.same_sign_runs`): the weights are divided by their maximum so the center day is 1. The run grows outward from the center day and stops at the first day that is not the same sign. A day outside the record also stops it.<br>**Verdict:** Correct but incomplete.<br>**Fix:** the equation now says the weights are center-scaled and that the record edge ends the run. |
| Same-sign degree-days | `warm_dd`, `cold_dd` | sum of weighted departures \(w\,r\) over those same days | K·day | Main | That length times the weighted mean departure of the run. The cold value is negative | **Old doc:** "that length times the average intensity of the same run".<br>**Ken's code** (`same_sign_runs`): the sum of \(w\,r\) over the run. Dividing by the duration gives the weighted mean of r, \(\sum w r / \sum w\).<br>**Verdict:** Correct, but "average intensity" was vague.<br>**Fix:** it now says "weighted mean departure". |
| Departure on the day | `warm_day`, `cold_day` | \(r\) on that day, kept only where \(r > 0\) (warm) or \(r < 0\) (cold) | K | Main | How far this day sits from the 49-day baseline. The cold value is negative | **Old doc:** equation "r on that day".<br>**Ken's code** (`regress_grid._daily_metrics`): r is used only on warm days (r > 0) or cold days (r < 0). Other days, and days with r exactly 0, are missing.<br>**Verdict:** Correct but incomplete.<br>**Fix:** the sign condition is now in the equation. |
| Window-weighted fraction | `warm_frac`, `cold_frac` | the weight on warm (cold) days in the window divided by the weight on the days with data | fraction (0–1) | Computed | Share of the window that is warm, or cold. Defined on every day with data. Days outside the record are left out. Where no day is exactly zero, the cold fraction is 1 minus the warm fraction. Below 0.5, warm days are rarer and tend to be larger, because departures average about zero in the window | **Old doc:** "sum of window weights on warm (cold) days / sum of weights on days with data", and "warm days are rarer and on average larger" below 0.5.<br>**Ken's code** (`stats.side_fractions`): matches the formula. It uses the raw tricube weights, not the center-scaled ones. This gives the same f, because f is a ratio. Days outside the record are left out of the denominator.<br>**Verdict:** Correct. The "on average larger" claim is only approximate, because it needs the departures in the window to average about zero.<br>**Fix:** "on average larger" became "tend to be larger, because departures average about zero in the window". |
| Excess fraction of warm days | `warm_excess` | \((f - 1/2)/(1/2) = 2f - 1\), with \(f\) = `warm_frac` | dimensionless, −1 to +1 | Main | Warm share minus cold share. Positive means more warm days than cold. The slope is twice the slope of \(f\), and every p-value is the same. There is no cold series | **Old doc:** gave the "unit" as \((f-1/2)/(1/2)\).<br>**Ken's code** (`regress_grid._daily_metrics`): `2 * warm_frac - 1`.<br>**Verdict:** The formula is correct. The "unit" was the formula again, not a unit.<br>**Fix:** the unit is now "dimensionless, −1 to +1". |
| Run mean | `warm_int`, `cold_int` | `warm_dd / warm_sign`, `cold_dd / cold_sign` | K | Computed, unused | The weighted mean departure over the run. Averaged over days, it approximately equals the mean departure on the day. It would be exact only with equal weights and runs that fit inside the window | **Old doc:** "Averaged over days, this matches the departure on the day". Ken's README says the same.<br>**Ken's code** (`same_sign_runs`, `_int`): `dd / sign`.<br>**Verdict:** Imprecise. It is exact only when the weights are equal and every run fits inside the window. With the tricube weights each day weights its run differently, and long runs are cut by the window, so it is approximate. This is my reasoning; I have not tested it numerically.<br>**Fix:** "matches" became "approximately equals", with the condition for exactness. |

## Which to use

| Goal | Warm | Cold | What it is | What changed, and why (old doc vs Ken's code) |
|---|---|---|---|---|
| Length | `warm_sign` | `cold_sign` | How many consecutive same-sign days, counted by the window weights | — |
| Magnitude and length together | `warm_dd` | `cold_dd` | Those same days added up | — |
| Magnitude | `warm_day` | `cold_day` | The departure on that day | — |
| Asymmetry | `warm_excess` | — | Warm share minus cold share. The cold version would be the negative of this series | **Old doc:** the cold cell was empty and the text said "Cold is the negative of this series".<br>**Ken's code** (`regress_grid.py`, `ONE_SIDED = ("excess",)`): there is no cold excess series.<br>**Verdict:** Correct.<br>**Fix:** the empty cell now holds "—", so it is clear that nothing is missing. |

## Still calculated, not in the current regression

**Where these live:**
- σ_T, I, σ_I and τ are in `stats.departure_stats` and `stats.timescale`.
- The window extremes are in `stats.moving_extremes`.
- The bridged spells are in `stats.day_spells`.
- The last table's measures are not stored functions. Each script builds them from \(r\) as it runs, in `regress_points.py`, `permute_grid.py`, `permute_points.py` and `test_size.py`.

The normalized departure \(z = r/s\) is no longer part of the grid run. Roles are relative to `regress_grid.py` as of `41fe104`.

**What changed, and why:**
- **Old doc:** said all of these "remain in `day_spells`, `departure_stats`".
- **Ken's code:** only the spread, the window extremes and the bridged spells are there. `sq`, the warm/cold means, the 0/1 indicator and q10/q90 are built in the scripts.
- **Verdict:** partly wrong.
- **Fix:** the "Where these live" list above names each location.

### Spread and persistence

| Metric | Code | Equation | Unit | Role | Meaning | What changed, and why (old doc vs Ken's code) |
|---|---|---|---|---|---|---|
| Spread of departures | `sigma_T` | \(\sqrt{\sum w(r-\bar r)^2 / \sum w}\), with weights renormalized at the ends of the record | K | Diagnostic | How large the swings are inside the window | **Old doc:** gave the formula without saying what happens at the ends of the record.<br>**Ken's code** (`stats.weighted_std`): in the first and last 24 days the window is cut at the record edge and the weights are renormalized.<br>**Verdict:** Correct but incomplete.<br>**Fix:** the equation now mentions the renormalized weights. The column header "Unit of r" became "Unit", because z is no longer used. |
| Running sum | `I` | \(I(t) = \sum_{t'\le t} r(t')\) | K·day | Intermediate | Departure accumulated from the start of the record | **Old doc:** correct.<br>**Ken's code** (`stats.integrate`): matches.<br>**Verdict:** Correct.<br>**Fix:** no change to the content. Only the "Unit of r" header was renamed to "Unit". |
| Spread of the running sum | `sigma_I` | the same weighted SD applied to \(I\) | K·day | Diagnostic | How far that accumulation wanders inside the window | Same as the running sum: **Verdict:** Correct. Only the header was renamed. |
| Persistence time | `tau` | \(\sigma_I / \sigma_T\) | days | Diagnostic | How long departures tend to stay on one side of zero | Same as the running sum: **Verdict:** Correct. Only the header was renamed. |

### Hottest and coldest days in the window

\(n_{\mathrm{eff}} = (\sum w)^2 / \sum w^2 \approx 35.3\), and rank \(k = 1, 2, 3\). Each is a weighted percentile with plotting position equal to (the weight below the day + half its own weight) / the total weight.

| Metric | Code | Position | Unit | Role | Meaning | What changed, and why (old doc vs Ken's code) |
|---|---|---|---|---|---|---|
| \(k\)-th hottest | `hot1`–`hot3` | \(1 - (k-\tfrac12)/n_{\mathrm{eff}}\) (98.6, 95.7, 92.9%) | K | Diagnostic | Warm tail of the window | **Old doc:** gave the position formula only.<br>**Ken's code** (`stats.extreme_levels`, `weighted_quantiles`): matches. Each value sits at (weight below + half its own weight) / total weight, and the percentile is interpolated.<br>**Verdict:** Correct but incomplete.<br>**Fix:** I added the percent values and the plotting-position sentence. I took the percentages from the older 20261206 doc and from the formula, and I have not recomputed n_eff with numpy. |
| \(k\)-th coldest | `cold1`–`cold3` | \((k-\tfrac12)/n_{\mathrm{eff}}\) (1.4, 4.3, 7.1%) | K | Diagnostic | Cold tail of the window | Same as the hottest row. |

### Bridged spell containing the day

\(C\) is the cumulative sum of the center-scaled weighted departures \(x\), taken inside the window.
- The run starts at the last minimum of \(C\) before the day.
- It ends at the first maximum of \(C\) at or after the day.
- The run can cross a short interruption.

| Metric | Code | Equation | Unit | Role | Meaning | What changed, and why (old doc vs Ken's code) |
|---|---|---|---|---|---|---|
| Spell sum | `warm_sum`, `cold_sum` | \(W = C_{\mathrm{high}} - C_{\mathrm{low}}\) | K·day | Dropped (still in `day_spells`) | Amplitude of the bridged run. The cold sum is negative | **Old doc:** marked "Dropped".<br>**Ken's code:** `stats.day_spells` still computes it. `regress_grid.py` no longer uses it.<br>**Verdict:** Correct but incomplete.<br>**Fix:** the role now reads "Dropped (still in `day_spells`)", so you can see the code still exists. |
| Weighted run length | `warm_wlen`, `cold_wlen` | sum of the window weights over the bridged run | days | Dropped (still in `day_spells`) | An earlier main duration. It barely lengthens when the true spell gets longer | Same as the spell sum. |
| Sum / peak | `warm_dur`, `cold_dur` | \(W / \max x\) inside the run | days | Dropped (still in `day_spells`) | The number of peak-intensity days that would add up to the same sum | Same as the spell sum. |
| Run length | `warm_len`, `cold_len` | number of days from the low point of \(C\) to the high point | days | Dropped (still in `day_spells`) | Calendar length of the bridged run | Same as the spell sum. |
| Participation ratio | `warm_pr`, `cold_pr` | \((\sum x)^2 / \sum x^2\) over the run | days | Dropped (still in `day_spells`) | Near the spell length when every day is equally warm, and near 1 when one day dominates | Same as the spell sum. |

### Squared departure, warm and cold days, and the two percentiles

These were never period summaries. Each one is a daily series regressed on daily \(G\), and its mean over the valid days is used only to express the slope as % per K. This is the one real error in the old doc.

| Metric | Code | Daily series | Unit | How it was tested against G | Where | Role | What changed, and why (old doc vs Ken's code) |
|---|---|---|---|---|---|---|---|
| Squared departure | `sq` | \(r(t)^2\) on every day | K² | OLS of the daily \(r^2\) on \(G\) | `regress_points`, `permute_grid`, `test_size` | Dropped | **Old doc:** "the one number for the period: average of the daily squares".<br>**Ken's code** (`regress_points.py`, `permute_grid.py`, `test_size.py`): r² is a daily series regressed on G (OLS). Its average over days is used only as the "mean" that divides the slope to give % per K.<br>**Verdict:** Wrong. It was not a period summary.<br>**Fix:** the table now describes the daily series and how it is regressed. |
| Warm-day departure | `warm_mean` | \(r\) on days with \(r > 0\) | K | OLS of \(r\) on the warm days | Same as above | Dropped | **Old doc:** "average of r over the warm days", one number for the period.<br>**Ken's code:** r on the warm days is regressed on G with OLS.<br>**Verdict:** Wrong in the same way.<br>**Fix:** as above. |
| Cold-day departure | `cold_mean` | \(r\) on days with \(r < 0\) | K | OLS of \(r\) on the cold days | `regress_points`, `permute_grid` | Dropped | **Old doc:** "average of r over the cold days", one number for the period.<br>**Ken's code:** r on the cold days is regressed on G with OLS.<br>**Verdict:** Wrong in the same way.<br>**Fix:** as above. |
| Warm-day indicator | `warm_frac` (old meaning) | 1 when \(r > 0\), 0 otherwise | — | OLS of the 0/1 indicator on \(G\) | `regress_points`, `permute_grid`, `test_size` | Dropped. The code name is reused for the window-weighted \(f\) | **Old doc:** "share of days that are warm".<br>**Ken's code:** the 0/1 indicator (r > 0) is regressed on G with OLS. The name `warm_frac` now also belongs to the window-weighted f in `stats.side_fractions`.<br>**Verdict:** Wrong in the same way, and the shared name is confusing.<br>**Fix:** as above, with the name clash stated. |
| Upper tail | `q90` | daily \(r\) | K | Quantile regression of \(r\) on \((1, G)\) at 0.9 | `regress_points` only | Dropped | **Old doc:** "90th percentile of every day in the period".<br>**Ken's code:** quantile regression of daily r on (1, G) at 0.9, in `regress_points.py` only (`regress.quantile_on_G`).<br>**Verdict:** Wrong in the same way.<br>**Fix:** as above. |
| Lower tail | `q10` | daily \(r\) | K | Quantile regression at 0.1 | `regress_points` only | Dropped | Same as the upper tail, at 0.1. |

## Changes from 20261210
1. The last table now describes each measure as a daily series regressed on G, not as a single number for the period. q10 and q90 are quantile regressions.
2. The doc now says where the dropped measures are calculated. `sq`, the warm/cold means, the 0/1 indicator and q10/q90 are built in the scripts, not in `day_spells` or `departure_stats`.
3. "Run mean matches the departure on the day" is now "approximately equals".
4. The column header "Unit of \(r\)" is now "Unit". The unit of the excess fraction is now dimensionless (−1 to +1).
5. The header now covers the boxcar alternative, the 24 days left out at each end, days with \(r = 0\), and center-scaled against raw weights. The last column of each row gives the detail.
6. "Warm days on average larger" is now "tend to be larger, because departures average about zero in the window".

---


# How Ken regresses each metric on G, and tests it, at every grid cell

The code is in `scripts/regress_grid.py`, `departures/regress.py` and `departures/permute.py` in Ken's repo. The same procedure runs for all seven metrics (the six main ones and `warm_excess`), for every complete land cell, for all days and for each season.

## Step 1. Build the daily series (`_daily_metrics`)

1. Take the cell's daily T and compute the departure r = T − moving mean (49-day tricube).
2. Compute the daily series `warm_sign`, `warm_dd`, `cold_sign`, `cold_dd`, and `warm_excess`. The `*_day` series is r itself.
3. Each metric also gets a validity mask, which is the days it is defined on:
   - `warm_*` is valid on days with r > 0.
   - `cold_*` is valid on days with r < 0.
   - `warm_excess` is valid on all days with data.
4. Days within 24 of either end of the record are dropped (`valid[half:-half]`). A season's regression also keeps only the days in its months.

So each cell and metric gives one daily series y(t) of about 62 years, with gaps on the days of the other sign. Warm and cold metrics are two separate regressions, each on its own subset of days.

## Step 2. The regressor G

G is the Berkeley Earth global land temperature, a 12-month mean interpolated to daily values (`global_annual_daily`). It is the same G for every cell. It is smooth and has a trend, so it works as the "global land warming" axis.

## Step 3. The slope (`ols_on_G`)

This is ordinary least squares of y on G with a smooth day-of-year intercept. It is done by the Frisch–Waugh trick:

1. Compute the mean of y for each of the 365 day-of-year slots over the valid days. Smooth it around the year with the same tricube window. Subtract it from y to get y_a.
2. Do the same for G to get g_a.
3. The slope is `Σ g_a·y_a / Σ g_a²`.

The unit is metric units per K of G. The day-of-year intercept removes the seasonal cycle of the metric, so only the change with G remains. Ken also stores `mean` (the mean of y over valid days) and `rel_slope` = slope / mean, which the maps show as the percentage change per K.

Because the regression uses only valid days, `warm_dd` is regressed on warm days only. Its slope answers how the warm-day degree-days change per K, given that the day is warm. It does not say whether warm days become more frequent. `warm_excess` is the metric that carries frequency.

## Step 4. The significance

Daily values within a window, and across neighbouring days, are strongly correlated, so a plain OLS p-value would be far too small. Ken computes three p-values. The main one is `p`.

**`p`, the main test (`year_shuffle_ar1` in `permute.py`)**

1. **Whole-year shuffles.** Lay the record out as 365-day years. A permutation reassigns the departures of whole years to other years, so the seasonal cycle and the within-year correlation stay intact. G stays where it is, so any real link between y and G is broken. Recompute the slope for each shuffle. The shuffled slopes give the null distribution.
2. **Year start offsets.** The year can start on any of the first 49 days of the record. There are 20 shuffles per offset, so 980 shuffles in total. Only complete years are used (62 years), and the same shuffles are used for every cell. The observed slope is the mean over offsets.
3. **Widening for year-to-year persistence.** Whole-year shuffles assume the years are independent, but real years are not (G itself is smooth). Ken computes ρ, the lag-1 correlation of the yearly sums of the regression scores (residual × g_a). He then multiplies the spread of the shuffled slopes by √((1+ρ)/(1−ρ)).
4. **The t-test.** t = slope / (widened spread). The p-value comes from a t-distribution with n_eff − 2 degrees of freedom, where n_eff = n_years·(1−ρ)/(1+ρ).

**Two comparison tests**
- **`p_window`.** An analytic standard error from non-overlapping 49-day blocks of the regression scores, with an AR(1) correction between blocks.
- **`p_year`.** The plain whole-year permutation p-value, with no widening.

Ken's null simulations (`test_size.py`) found that `p` gave the rejection rate closest to 5%, which is why it is the main test.

## Step 5. Multiple cells (a map has thousands)

- **Land-area share with p ≤ 0.05.** This is weighted by cos(lat) × land fraction. It is compared with the same share computed under each shuffle, which gives the share expected by chance alone. The 95th percentile of that is the "chance alone" level, and the field p-value is the fraction of shuffles at least as extreme as the observed share. This is field significance. It is valid because the same shuffles are used for every cell, so spatial correlation is kept.
- **FDR.** Benjamini–Hochberg at q = 0.10 across the cells of each map.

## What this means for your step 1

Things to compare as you "explore the regression methods and their differences":

- **Regressor:** daily G (12-month mean, PCHIP to daily), with the day-of-year intercept. A year-based regression would be another choice.
- **Subset of days:** warm and cold metrics are regressed on conditional subsets. This is a design choice with consequences, because the selection of days changes with G.
- **Edge days:** the first and last 24 days are dropped. This is the "edge mask" you postponed.
- **Test type:** the whole-year shuffle, with Ken's AR(1) widening, was chosen because of size tests, not by theory.
- **Feb 29:** Ken's shuffle code already leaves Feb 29 out, which matches your 365-day series.

I have not run any of this. It comes from reading the code. If you want, I can next write a short comparison of options for the regression (for example daily G vs annual G, OLS vs quantile regression, `p` vs `p_window`).

---

# How Ken's significance (`p`) is calculated

The question the test answers is this: if a cell's metric had no real link to G, how large a slope would you get by chance, and is the observed slope larger than that? Daily values are strongly correlated, so a textbook t-test on 20,000 days would be badly over-confident. Ken avoids it with a permutation test, with a correction on top.

## A. What the slope is
- The slope b is the OLS slope of y on G, after both have had their day-of-year means removed. It is computed on the valid days of the metric.
- The remaining question is how large b would be if only noise were present.

## B. The shuffle null (`permutation_slopes`, whole-year scheme)
1. **Lay the record out in years.** Feb 29 is removed, so every year has 365 columns. Each day gets a calendar position, and the record becomes a grid of years × 365 days.
2. **Keep only complete years.** Only years entirely inside the record count (62 of them). Partial years are removed for the observed slope and for the shuffles alike.
3. **Shuffle whole years.** The departures of year A are given to year B, with all 365 days moving together. G stays where it is.
   - The seasonal cycle is kept, because a day moves to the same calendar day of another year.
   - The correlation of days within a year is kept, because the whole year moves as one block.
   - The link between y and the trend in G is broken, because G's pattern over the years no longer matches the order of y.
4. **Compute the slope for each shuffle.** This uses block sums for speed. The year is cut into blocks of 49 days. For each block, y is summed over the valid days of the year it came from, and G is replaced by the block mean of the target year (G is a 12-month average, so it hardly changes within a block). The shuffled slope is `Σ G_block · y_block_sum / Σ G_block² · valid_days`.
5. **Repeat over year start offsets.** The year can start on any of the first 49 days of the record, which averages away the effect of where the cut falls. There are 20 shuffles per offset, so 980 in all. Offset o drops the first o days and takes o more at the end, so each layout has the same 62 years.
6. **The observed slope** is the average over the 49 offsets.
7. **The same shuffles are used for every cell** (fixed seed), which is needed for the field test below.

From the 980 shuffled slopes Ken takes the spread of the null: `null_sd` = the root mean square of those slopes.

## C. Why a correction is needed (`year_shuffle_ar1`)
Shuffling years assumes that the years are independent of each other. They are not. Metrics have multi-year persistence, for example El Niño years or slow decadal swings. Because G is smooth, that slow noise has a strong effect on a slope. A plain shuffle then understates the spread of slopes, and gives too many false positives.

Ken estimates the size of that persistence and widens the null:
1. **Yearly scores.** For each cell, he forms the regression score e × g_a (the residual times the adjusted G) and sums it over each year (a block of 365 days). This is the contribution of each year to the slope.
2. **Year-to-year correlation ρ.** He centres the yearly sums and takes the lag-1 autocorrelation (the correlation of each year with the previous one). ρ is clipped to between 0 and 0.95 and averaged over several block phases (0, 7, 14 … days).
3. **Widening.** The null spread is multiplied by √((1+ρ)/(1−ρ)). This is the standard AR(1) factor for the uncertainty of a sum of correlated values. If ρ = 0.3, the factor is 1.36. If ρ = 0, it is 1.
4. **Effective number of years.** n_eff = n_years × (1−ρ)/(1+ρ). With 62 years and ρ = 0.3, n_eff ≈ 33.

## D. The p-value
- t = observed slope / (null_sd × √((1+ρ)/(1−ρ)))
- p = 2 × (probability beyond |t| in a t-distribution with n_eff − 2 degrees of freedom), two-sided.

So the permutation gives the shape and scale of the noise, and the AR(1) factor and the t-distribution allow for the smaller effective sample.

## E. The other two p-values, for comparison
- **`p_year`.** The plain permutation p-value, with no widening: (1 + number of shuffles with |slope| ≥ |observed|) / (1 + 980).
- **`p_window`.** The analytic version, with no shuffling. The scores are summed over blocks of 49 days. The variance of the slope comes from those block sums, with the AR(1) factor applied between blocks, and the t-test uses n_eff from the blocks.

Ken's `test_size.py` runs synthetic series with no link to G and checks how often each test says p ≤ 0.05. The widened whole-year test came closest to 5%, which is why it is the main one.

## F. Many cells at once
- **Field significance.** For each of the 980 shuffles, he computes the share of land area (weighted by cos(lat) × land fraction) where the shuffled slope would be significant. This gives the distribution of the "significant area" under no real relation. The observed significant area is compared with it: `chance_95pct` is its 95th percentile, and field p = (1 + the number of shuffles with at least the observed area) / (1 + 980). The shared shuffles keep the spatial correlation between cells.
- **FDR.** Benjamini–Hochberg at q = 0.10 across the cells of each map.

I read the code and did not run any of this. The exact numbers, such as ρ and n_eff per cell, come out only when the script is run.