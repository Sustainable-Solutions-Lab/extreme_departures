"""Regression of a departure metric on the global mean temperature G, with significance.

This follows the colleague's daily regression (extreme-departures: regress.py, permute.py
and regress_grid.py). For each land cell:

1. Day-of-year adjustment. The metric and G each lose their mean for the calendar day
   (averaged over the years, smoothed around the year with the tricube window).
2. Slope. The adjusted metric is regressed on the adjusted G. The year can be cut at
   any of ``width`` start days; the slope is the mean over these cuts, and it is the
   slope that is both mapped and tested.
3. Shuffles. Whole years are moved to other years, so the link to G is broken but
   the season and the correlation within a year stay. The spread of the shuffled
   slopes (``null_sd``) is the noise level.
4. Year-to-year correlation rho of the yearly sums of the regression score, and the
   effective number of years n_eff = n_years (1 - rho) / (1 + rho).
5. p-value: t = slope / (null_sd sqrt((1 + rho) / (1 - rho))), from a t distribution
   with n_eff - 2 degrees of freedom. ``crit`` is the slope that gives p = 0.05.
6. Field significance: the land area with p <= 0.05, compared with the same area under
   each shuffle. The same shuffles are used for every cell.
7. FDR: Benjamini-Hochberg across the cells of the map.

Differences from the colleague's code: the slope in the map is the slope in the test;
the weights are cos(latitude) only; the days are those where G exists (G is a centered
365-day mean, so it is missing in the first and last 182 days); only the main p-value
is computed, for all days and for each season (DJF, MAM, JJA, SON); the year-to-year correlation uses the same adjusted metric,
adjusted G and slope as the test.

A season is the same test with the days of the other months set to missing
(``get_season_trend_relationship``).

Day weights (``regression_weights``): "none" gives every day weight 1. "equal" gives every
day of a spell weight 1/L', where L' is the number of days of that spell that enter the
regression, so each spell counts once instead of once per day. The slope, the day-of-year
mean, the shuffled slopes, the year-to-year correlation and the mean all use the weights.
"""

import numpy as np
import xarray as xr
from scipy import stats

from scripts.extreme_metrics import OUTPUT_DIR, _whole_runs
from scripts.loess_fit import neighborhood_steps
from scripts.seasonal_cycle import _day_of_year_index
from scripts.weighted_mean import tricube_weights

YEAR = 365
N_PER_OFFSET = 20  # daily regression: shuffles for each year start
SEED = 12345
CELL_CHUNK = 500
PHASE_STEP = 7  # start days of the yearly blocks for rho: 0, 7, 14, ...
REGRESSION_WEIGHTS = ("none", "equal")  # "equal": each day weighs 1/L', so each spell counts once
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
SIGNIFICANCE_P = 0.05
FDR_Q = 0.10


def _trend_path(
    data_source,
    departure_source,
    detrending_scale,
    metric_name,
    test_box_degrees=None,
    tag="",
):
    """Return the saved file for the trends of one metric (``tag`` is "" for all days and "_<season>" for a season, then "_eqw" for equal spell weights)."""
    suffix = f"_test_box{test_box_degrees:g}deg" if test_box_degrees else ""
    name = f"{data_source}_{departure_source}_{metric_name}_{detrending_scale}{tag}{suffix}.nc"
    return OUTPUT_DIR / "metric_trends" / name


def _weights_tag(regression_weights):
    """Return the file-name tag of the day weights: "" for ``none`` (the original names), "_eqw" for ``equal``."""
    if regression_weights not in REGRESSION_WEIGHTS:
        raise ValueError(f"regression_weights must be one of {REGRESSION_WEIGHTS}: {regression_weights}")
    return "" if regression_weights == "none" else "_eqw"


def _day_weights(values, regression_weights):
    """Return the weight of each day, shape (time, cell); days that are missing have weight 0.

    ``none``: every day weighs 1. ``equal``: every day weighs 1/L', with L' the number of days
    of its spell that are in ``values`` (the days that enter the regression), so each spell
    weighs 1 in total. A spell is a run of consecutive finite days of the same sign (the days
    of the other sign are missing in ``ws_*`` and ``cs_*``; ``ws_excess`` has runs of +1 and of -1).
    A day with exactly zero value belongs to no spell and gets weight 0.
    """
    finite = np.isfinite(values)
    if regression_weights == "none":
        return finite.astype(np.float64)
    if regression_weights != "equal":
        raise ValueError(f"regression_weights must be one of {REGRESSION_WEIGHTS}: {regression_weights}")
    sign = np.sign(values)
    length = np.fmax(_whole_runs(sign, True)[0], _whole_runs(sign, False)[0])  # NaN outside spells
    return np.where(np.isfinite(length), 1.0 / length, 0.0)


def _day_of_year_mean(values, weights, day, width):
    """Weighted mean of ``values`` for each calendar day, smoothed around the year.

    ``values`` and ``weights`` are (time, cell); days with weight 0 are left out. The 365
    calendar means are smoothed with the tricube window, which wraps from 31 December to
    1 January. Sums and weights are smoothed alike, so a calendar day with less weight
    counts less. The result is returned for every day, shape (time, cell).
    """
    kernel = tricube_weights(width)
    half = (width - 1) // 2
    total = np.zeros((YEAR, values.shape[1]))
    count = np.zeros((YEAR, values.shape[1]))
    for calendar_day in range(YEAR):
        rows = day == calendar_day
        total[calendar_day] = np.where(weights[rows] > 0, values[rows] * weights[rows], 0.0).sum(axis=0)
        count[calendar_day] = weights[rows].sum(axis=0)
    around = (np.arange(YEAR)[:, None] + np.arange(-half, half + 1)) % YEAR
    smooth_total = np.einsum("k,dkc->dc", kernel, total[around])
    smooth_count = np.einsum("k,dkc->dc", kernel, count[around])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = smooth_total / smooth_count
    return mean[day]


def _year_layout(array, offset, n_years):
    """Return ``n_years`` whole years of a (time, cell) array, the first starting at row ``offset``."""
    rows = array[offset : offset + n_years * YEAR]
    return rows.reshape(n_years, YEAR, array.shape[1])


def _block_sizes(width):
    """Return the lengths of the blocks of ``width`` days that cut a year (the last is shorter)."""
    return np.diff(np.append(np.arange(0, YEAR, width), YEAR))


def _block_sums(layout, width):
    """Sum a (year, day, cell) layout over blocks of ``width`` days, giving (year, block, cell)."""
    return np.add.reduceat(layout, np.arange(0, YEAR, width), axis=1)


def _yearly_sums(array, start):
    """Sum a (time, cell) array over consecutive 365-day blocks that begin at row ``start``."""
    n_years = (array.shape[0] - start) // YEAR
    rows = array[start : start + n_years * YEAR]
    return rows.reshape(n_years, YEAR, -1).sum(axis=1)


def _slope_and_null(adjusted, weights, g_adjusted, width, permutations):
    """Return the slope on G, and the slopes of the shuffled years.

    ``adjusted`` is the adjusted metric times the day weight (zero on days that are not
    valid), ``weights`` the day weights, both (time, cell); ``g_adjusted`` is (time, 1).
    ``permutations`` is (year start, shuffle, year): the year that moves into each place.

    For each year start, the slope is sum(g w y) / sum(g g w) over the days of whole
    years. A shuffled slope uses block sums of w y and w, with G replaced by its block
    mean, since G hardly changes within a block. With weights of 0 and 1 this is the plain
    regression on the valid days.
    """
    n_start, _, n_years = permutations.shape
    counts = weights
    sizes = _block_sizes(width)[None, :, None]
    slopes, null = [], []
    for start in range(n_start):
        y = _year_layout(adjusted, start, n_years)
        v = _year_layout(counts, start, n_years)
        g = _year_layout(g_adjusted, start, n_years)
        slopes.append((g * y).sum(axis=(0, 1)) / (g * g * v).sum(axis=(0, 1)))
        y_sum = _block_sums(y, width)
        v_sum = _block_sums(v, width)
        g_mean = _block_sums(g, width) / sizes
        for order in permutations[start]:
            numerator = (g_mean * y_sum[order]).sum(axis=(0, 1))
            denominator = (g_mean**2 * v_sum[order]).sum(axis=(0, 1))
            null.append(numerator / denominator)
    return np.mean(slopes, axis=0), np.array(null)


def _year_correlation(score, weights):
    """Return rho and the effective number of years from yearly sums of the regression score.

    The years are 365-day blocks cut from start days 0, 7, 14, ... of the record. For
    each cut the yearly sums are centered, rho is their lag-1 correlation (kept between
    0 and 0.95), and n_eff = n_years (1 - rho) / (1 + rho). The results are averaged
    over the cuts.
    """
    starts = range(0, YEAR, PHASE_STEP)
    rho_sum = np.zeros(score.shape[1])
    n_eff_sum = np.zeros(score.shape[1])
    for start in starts:
        sums = _yearly_sums(score, start)
        used = _yearly_sums(weights, start) > 0
        n_used = np.maximum(used.sum(axis=0), 1)
        centered = np.where(used, sums - sums.sum(axis=0) / n_used, 0.0)
        spread = (centered**2).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = np.where(spread > 0, (centered[1:] * centered[:-1]).sum(axis=0) / spread, 0.0)
        rho = np.clip(rho, 0.0, 0.95)
        rho_sum += rho
        n_eff_sum += n_used * (1 - rho) / (1 + rho)
    return rho_sum / len(starts), n_eff_sum / len(starts)


def _significance(slope, null, rho, n_eff):
    """Return ``null_sd``, the p-value, and the critical slope (the slope that gives p = 0.05).

    ``null`` holds the shuffled slopes, shape (shuffle, cell). The spread of the shuffled
    slopes is widened by sqrt((1 + rho) / (1 - rho)) for year-to-year correlation, and
    the t-test has n_eff - 2 degrees of freedom. Used by the daily regression, for all days and for each season.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        null_sd = np.sqrt(np.mean(null**2, axis=0))
        scale = null_sd * np.sqrt((1 + rho) / (1 - rho))
        t = np.where(scale > 0, slope / scale, np.nan)
        degrees = np.maximum(n_eff - 2, 1.0)
        p = 2 * stats.t.sf(np.abs(t), degrees)
        crit = stats.t.isf(SIGNIFICANCE_P / 2, degrees) * scale
    return null_sd, p, crit


def _trend_chunk(values, g_adjusted, day, width, permutations, regression_weights):
    """Return the slope, p-value and related fields for a block of cells, and the shuffled slopes.

    ``values`` is the metric on the days where G exists, shape (time, cell), with
    missing values on days where the metric is not defined. Each day is weighted by
    ``_day_weights``; ``mean`` is the weighted mean (the spell mean for ``equal``).
    """
    weights = _day_weights(values, regression_weights)
    used = weights > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        adjusted = np.where(used, weights * (values - _day_of_year_mean(values, weights, day, width)), 0.0)
        slope, null = _slope_and_null(adjusted, weights, g_adjusted, width, permutations)
        score = np.where(used, adjusted - slope * weights * g_adjusted, 0.0) * g_adjusted
        rho, n_eff = _year_correlation(score, weights)
        mean = np.where(used, weights * values, 0.0).sum(axis=0) / weights.sum(axis=0)
    null_sd, p, crit = _significance(slope, null, rho, n_eff)
    fields = {
        "slope": slope,
        "mean": mean,
        "p": p,
        "rho": rho,
        "n_eff": n_eff,
        "null_sd": null_sd,
        "crit": crit,
    }
    return fields, null


def fdr_mask(p, q=FDR_Q):
    """Return True where p is significant with false discovery rate ``q`` (Benjamini-Hochberg)."""
    present = np.isfinite(p)
    sorted_p = np.sort(p[present])
    n = sorted_p.size
    passed = np.flatnonzero(sorted_p <= q * np.arange(1, n + 1) / n)
    limit = sorted_p[passed.max()] if passed.size else -1.0
    return present & (p <= limit)


def _area_weights(p, weight):
    """Return the weights of the cells that have a p-value, scaled to sum to 1."""
    w = np.where(np.isfinite(p), weight, 0.0)
    return w / w.sum()


def _field_significance(p, slope, fdr, weight, shuffle_area):
    """Return the area with p <= 0.05, the same area under the shuffles, and the field p-value.

    ``shuffle_area`` is (2, shuffle): the weight of cells whose shuffled slope is beyond
    +crit and beyond -crit. Areas are shares of the weight of the cells with a p-value.
    For the total (``""``), the positive and the negative slopes: the observed area,
    the 95th percentile of the shuffled areas ("chance alone"), and
    field p = (1 + number of shuffles with at least the observed area) / (1 + shuffles).
    """
    w = _area_weights(p, weight)
    significant = np.isfinite(p) & (p <= SIGNIFICANCE_P)
    shuffled = shuffle_area / np.where(np.isfinite(p), weight, 0.0).sum()
    observed = {
        "": (w * significant).sum(),
        "_pos": (w * (significant & (slope > 0))).sum(),
        "_neg": (w * (significant & (slope < 0))).sum(),
    }
    chance = {"": shuffled.sum(axis=0), "_pos": shuffled[0], "_neg": shuffled[1]}
    result = {"area_fdr": float((w * fdr).sum())}
    for tag, area in observed.items():
        result[f"area_p{tag}"] = float(area)
        result[f"chance_95pct{tag}"] = float(np.percentile(chance[tag], 95))
        result[f"field_p{tag}"] = float((1 + np.sum(chance[tag] >= area)) / (1 + chance[tag].size))
    return result


def _run_chunks(series, rows, chunk_function):
    """Apply ``chunk_function`` to blocks of cells and return the fields and the shuffle areas.

    ``rows`` selects the days of ``series`` that are read. The function takes the values
    (time, cell) and returns a dict of per-cell fields (with ``p`` and ``crit``) and the shuffled
    slopes (shuffle, cell). The shuffle areas, shape (2, shuffle), are the
    weight of the cells whose shuffled slope is beyond +crit and beyond -crit.
    """
    n_cell = int(series.sizes["cell"])
    weight = np.cos(np.deg2rad(np.asarray(series.latitude.values, dtype=np.float64)))
    fields, shuffle_area = {}, None
    for start in range(0, n_cell, CELL_CHUNK):
        stop = min(start + CELL_CHUNK, n_cell)
        print(f"{series.name} trend: cells {start}-{stop} of {n_cell}")
        block = series.isel(time=rows, cell=slice(start, stop))
        values = np.asarray(block.transpose("time", "cell").values, dtype=np.float64)
        result, null = chunk_function(values)
        if shuffle_area is None:
            fields = {name: np.full(n_cell, np.nan) for name in result}
            shuffle_area = np.zeros((2, null.shape[0]))
        counted = weight[start:stop] * np.isfinite(result["p"])
        shuffle_area[0] += ((null > result["crit"]) * counted).sum(axis=1)
        shuffle_area[1] += ((null < -result["crit"]) * counted).sum(axis=1)
        for name, value in result.items():
            fields[name][start:stop] = value
    return fields, shuffle_area


def _trend_dataset(series, fields, shuffle_area, attrs):
    """Return the results of one regression as a Dataset over the cells of ``series``.

    Adds the slope as a share of the size of the mean, the FDR flag, the field
    significance and the mean rho and n_eff. ``attrs`` are added to the dataset attributes.
    """
    metric_name = str(series.name)
    latitude = np.asarray(series.latitude.values, dtype=np.float64)
    weight = np.cos(np.deg2rad(latitude))
    slope, mean, p = fields["slope"], fields["mean"], fields["p"]
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = slope / np.abs(mean)
    if metric_name == "ws_excess":
        relative[:] = np.nan  # its mean is near zero, so a percentage has no meaning
    fdr = fdr_mask(p)
    w = _area_weights(p, weight)
    all_attrs = {
        "metric_name": metric_name,
        "metric_units": str(series.attrs.get("units", "")),
        "metric_long_name": str(series.attrs.get("long_name", metric_name)),
        "n_shuffles": int(shuffle_area.shape[1]),
        "mean_rho": float(np.sum(w * fields["rho"])),
        "mean_n_eff": float(np.sum(w * fields["n_eff"])),
        **_field_significance(p, slope, fdr, weight, shuffle_area),
        **attrs,
    }
    cell = ("cell",)
    data = {name: (cell, values) for name, values in fields.items()}
    data["rel_slope"] = (cell, relative)
    data["fdr"] = (cell, fdr.astype(np.int8))
    data["shuffle_area"] = (("sign", "shuffle"), shuffle_area)
    coords = {
        "latitude": (cell, latitude),
        "longitude": (cell, np.asarray(series.longitude.values, dtype=np.float64)),
        "sign": ["pos", "neg"],
        "latitude_axis": ("latitude_axis", np.asarray(series.attrs["latitude_axis"])),
        "longitude_axis": ("longitude_axis", np.asarray(series.attrs["longitude_axis"])),
    }
    dataset = xr.Dataset(data, coords=coords, attrs=all_attrs)
    dataset["slope"].attrs["units"] = f"{all_attrs['metric_units']} per K"
    return dataset


def _compute_trends(series, warming_series, detrending_scale, regression_weights="none"):
    """Return the regression of one metric (time, cell) on G, for every cell, as a Dataset.

    ``regression_weights`` is "none" (each day weighs 1) or "equal" (each spell weighs 1).
    """
    _weights_tag(regression_weights)  # checks the value
    if not np.array_equal(series.time.values, warming_series.time.values):
        raise ValueError("The metric and the global series must have the same days.")
    width = neighborhood_steps(detrending_scale)
    g_all = np.asarray(warming_series.values, dtype=np.float64)
    present = np.flatnonzero(np.isfinite(g_all))
    first, last = int(present[0]), int(present[-1])
    if present.size != last - first + 1:
        raise ValueError("The global series has missing days between its first and last day.")
    days = series.time.isel(time=slice(first, last + 1))
    g = g_all[first : last + 1]
    day = _day_of_year_index(days)
    n_years = (g.size - (width - 1)) // YEAR
    if n_years < 3:
        raise ValueError("Too few whole years for the shuffle test.")
    g_adjusted = g[:, None] - _day_of_year_mean(g[:, None], np.ones((g.size, 1)), day, width)

    # the same shuffles for every cell: for each year start, N_PER_OFFSET orders of the years
    rng = np.random.default_rng(SEED)
    permutations = np.array(
        [[rng.permutation(n_years) for _ in range(N_PER_OFFSET)] for _ in range(width)]
    )

    fields, shuffle_area = _run_chunks(
        series,
        slice(first, last + 1),
        lambda values: _trend_chunk(values, g_adjusted, day, width, permutations, regression_weights),
    )
    attrs = {
        "regression_scale": "daily",
        "regression_weights": regression_weights,
        "first_day": str(days.values[0])[:10],
        "last_day": str(days.values[-1])[:10],
        "n_years": int(n_years),
    }
    return _trend_dataset(series, fields, shuffle_area, attrs)


def annual_metric_means(values, row_year, years, half):
    """Return the mean of the metric over the valid days of each year, shape (year, cell).

    The first and last ``half`` days of the record, where the runs are cut by the
    ends of the record, are left out. A year with no valid day is missing.
    Used by ``spell_metrics.py``, not by the regressions.
    """
    usable = np.isfinite(values)
    usable[:half] = False
    usable[values.shape[0] - half :] = False
    means = np.full((years.size, values.shape[1]), np.nan)
    for index, year in enumerate(years):
        rows = row_year == year
        count = usable[rows].sum(axis=0)
        total = np.where(usable[rows], values[rows], 0.0).sum(axis=0)
        means[index] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return means


def _open_trends(path):
    """Open the saved trends and keep the source grid axes on every cell variable."""
    print("Reading saved file:", path)
    with xr.open_dataset(path) as opened:
        dataset = opened.load()
    for name in dataset.data_vars:
        if "cell" in dataset[name].dims:
            dataset[name].attrs["latitude_axis"] = np.asarray(dataset["latitude_axis"].values)
            dataset[name].attrs["longitude_axis"] = np.asarray(dataset["longitude_axis"].values)
    return dataset


def _read_or_compute_trends(
    metrics,
    compute,
    tag,
    data_source,
    departure_source,
    detrending_scale,
    test_box_degrees,
):
    """Return the saved trends of one metric, computing them with ``compute(series)`` if there is no file."""
    metric_name = str(metrics.attrs["metric_name"])
    path = _trend_path(
        data_source,
        departure_source,
        detrending_scale,
        metric_name,
        test_box_degrees,
        tag,
    )
    if not path.exists():
        dataset = compute(metrics[metric_name])
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Saving file:", path)
        dataset.to_netcdf(path)
    return _open_trends(path)


def get_warming_trend_relationship(
    metrics,
    warming_series,
    data_source,
    departure_source,
    detrending_scale,
    test_box_degrees=None,
    regression_weights="none",
):
    """Return the daily regression of one metric on G for every cell, reading or writing its file.

    ``metrics`` is the dataset from ``extreme_metrics`` and ``warming_series`` the
    centered 365-day global mean (missing in its first and last 182 days). The file is
    ``output/metric_trends/{data_source}_{departure_source}_{metric_name}_{detrending_scale}.nc``,
    with ``_eqw`` after the scale for ``regression_weights="equal"`` and
    ``_test_box<degrees>deg`` before the extension for a test subset.
    """
    return _read_or_compute_trends(
        metrics,
        lambda series: _compute_trends(series, warming_series, detrending_scale, regression_weights),
        _weights_tag(regression_weights),
        data_source,
        departure_source,
        detrending_scale,
        test_box_degrees,
    )


def _compute_season_trends(series, warming_series, detrending_scale, season, regression_weights="none"):
    """Return the daily regression of one metric on G using only the days of ``season``.

    The days of the other months are set to missing, and the daily regression leaves
    missing days out of every sum, so no other change is needed.
    """
    in_season = series.time.dt.month.isin(SEASONS[season])
    masked = series.where(in_season)
    masked.attrs.update(series.attrs)
    dataset = _compute_trends(masked, warming_series, detrending_scale, regression_weights)
    dataset.attrs["season"] = season
    return dataset


def get_season_trend_relationship(
    metrics,
    warming_series,
    season,
    data_source,
    departure_source,
    detrending_scale,
    test_box_degrees=None,
    regression_weights="none",
):
    """Return the daily regression of one metric on G for the days of one season, reading or writing its file.

    ``season`` is a key of ``SEASONS`` (DJF is Dec, Jan, Feb). The file is named like the
    all-days one, with ``_<season>`` after the detrending scale.
    """
    return _read_or_compute_trends(
        metrics,
        lambda series: _compute_season_trends(
            series, warming_series, detrending_scale, season, regression_weights
        ),
        f"_{season}{_weights_tag(regression_weights)}",
        data_source,
        departure_source,
        detrending_scale,
        test_box_degrees,
    )
