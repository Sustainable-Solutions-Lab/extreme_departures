"""Yearly spell metrics: simpler counterparts of the same-sign run measures.

A warm spell is a run of consecutive days with a positive departure, and a cold spell
a run of consecutive days with a negative departure. A day with a departure of exactly
zero belongs to neither. Each metric has one value per calendar year:

- ``*_spell_len``: the mean length of the spells, in days. Each spell counts once.
- ``*_spell_dd``: the mean sum of the departures over the spells, in K day. It is
  negative for cold spells.
- ``*_day_mean``: the mean departure over the warm (cold) days, in K.

A spell belongs to the year of its first day, even if it runs into the next year. The
first and last half window of the record are left out, where the runs are cut by the
ends of the record. Only complete calendar years are used.

The same-sign run measures in ``extreme_metrics.py`` are the daily counterparts:
``warm_sign``, ``warm_dd`` and ``warm_day`` (and the cold ones). They count each day
once, so a long spell counts on many days; here each spell counts once.

Four more yearly metrics use the same spells and the same year rule, to separate the
two ways of counting. With L the length and S the sum of the departures of a spell:

- ``*_spell_len_daywt``: mean over the days of the spell length, sum(L^2) / sum(L).
- ``*_spell_dd_daywt``: mean over the days of the spell sum, sum(L S) / sum(L).
- ``*_spell_len_sd``: standard deviation of the spell lengths (all spells, ddof 0).
- ``*_spell_len_vm``: variance of the spell lengths divided by their mean.

Because sum(L^2) / sum(L) = mean(L) + variance(L) / mean(L), the day-weighted length is
the spell mean plus ``*_spell_len_vm``, exactly.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from scripts.extreme_metrics import OUTPUT_DIR, run_numbers
from scripts.loess_fit import neighborhood_steps
from scripts.metric_trends import CELL_CHUNK, annual_metric_means
from scripts.seasonal_cycle import _complete_years
from scripts.weighted_mean import check_land_cells

# name after the side: kind of value
_NAME_KIND = {
    "spell_len": "len",
    "spell_dd": "dd",
    "day_mean": "day",
    "spell_len_daywt": "len_daywt",
    "spell_dd_daywt": "dd_daywt",
    "spell_len_sd": "len_sd",
    "spell_len_vm": "len_vm",
}
# name: (warm side, kind of value)
SPELL_METRICS = {
    f"{side}_{name}": (side == "warm", kind)
    for side in ("warm", "cold")
    for name, kind in _NAME_KIND.items()
}
# the daily metric of extreme_metrics.py that answers the same question
SPELL_METRIC_COUNTERPART = {
    f"{side}_{name}": f"{side}_{main}"
    for side in ("warm", "cold")
    for name, main in (("spell_len", "sign"), ("spell_dd", "dd"), ("day_mean", "day"))
}
# metric counted per day: (the same spells counted per spell, the main daily metric)
SAME_SPELL_PARTNER = {
    f"{side}_{name}": (f"{side}_{spell}", f"{side}_{main}")
    for side in ("warm", "cold")
    for name, spell, main in (
        ("spell_len_daywt", "spell_len", "sign"),
        ("spell_dd_daywt", "spell_dd", "dd"),
    )
}
_KIND_ATTRS = {
    "len": ("days per spell", "Mean length of the {side} spells that start in the year"),
    "dd": ("K day", "Mean sum of the departures over the {side} spells that start in the year"),
    "day": ("K", "Mean departure on the {side} days of the year"),
    "len_daywt": ("days in spell", "Mean over the days of the length of the {side} spell the day is in, spells that start in the year"),
    "dd_daywt": ("K day", "Mean over the days of the sum of the departures of the {side} spell the day is in, spells that start in the year"),
    "len_sd": ("days in spell", "Standard deviation of the lengths of the {side} spells that start in the year"),
    "len_vm": ("days in spell", "Variance divided by mean of the lengths of the {side} spells that start in the year"),
}
METRIC_ATTRS = {
    name: {
        "units": _KIND_ATTRS[kind][0],
        "long_name": _KIND_ATTRS[kind][1].format(side="warm" if warm else "cold"),
    }
    for name, (warm, kind) in SPELL_METRICS.items()
}


def _spell_path(data_source, departure_source, detrending_scale, metric_name, test_box_degrees=None):
    """Return the saved file for one spell metric."""
    suffix = f"_test_box{test_box_degrees:g}deg" if test_box_degrees else ""
    name = f"{data_source}_{departure_source}_{metric_name}_{detrending_scale}{suffix}.nc"
    return OUTPUT_DIR / "spell_metrics" / name


def _year_statistic(kind, start_year, length, total, n_years):
    """Return the yearly value of one kind from the spells of one cell.

    ``start_year`` is the year index of the first day of each spell (-1 if the year is
    not used), ``length`` and ``total`` the length and the sum of departures of each
    spell. A year without a spell is missing.
    """
    used = start_year >= 0
    year = start_year[used]

    def by_year(amount):
        return np.bincount(year, weights=amount[used], minlength=n_years)

    count = np.bincount(year, minlength=n_years).astype(np.float64)
    sum_length, sum_length_squared = by_year(length), by_year(length**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sum_length / count
        variance = np.maximum(sum_length_squared / count - mean**2, 0.0)
        values = {
            "len": mean,
            "dd": by_year(total) / count,
            "len_daywt": sum_length_squared / sum_length,
            "dd_daywt": by_year(length * total) / sum_length,
            "len_sd": np.sqrt(variance),
            "len_vm": variance / mean,
        }[kind]
    return np.where(count > 0, values, np.nan)


def _yearly_values(values, positive, kind, row_year, years, half):
    """Return the yearly metric of a block of cells, shape (year, cell).

    ``values`` are the departures (time, cell). A year without a spell (or a warm
    day) is missing.
    """
    selected = values > 0 if positive else values < 0
    if kind == "day":
        return annual_metric_means(np.where(selected, values, np.nan), row_year, years, half)
    selected[:half] = False
    selected[values.shape[0] - half :] = False
    first_day, run_number = run_numbers(selected)
    year_index = np.full(row_year.size, -1)
    for index, year in enumerate(years):
        year_index[row_year == year] = index
    result = np.full((years.size, values.shape[1]), np.nan)
    for cell in range(values.shape[1]):
        chosen = selected[:, cell]
        numbers = run_number[chosen, cell]
        length = np.bincount(numbers)[1:].astype(np.float64)
        total = np.bincount(numbers, weights=values[chosen, cell])[1:]
        start_year = year_index[first_day[:, cell]]  # the year of each spell's first day
        result[:, cell] = _year_statistic(kind, start_year, length, total, years.size)
    return result


def _compute_spell_metric(departures, detrending_scale, metric_name):
    """Return one yearly spell metric for every cell as a Dataset with dimensions (year, cell)."""
    positive, kind = SPELL_METRICS[metric_name]
    years = _complete_years(departures.time)
    row_year = np.asarray(departures.time.dt.year.values)
    half = (neighborhood_steps(detrending_scale) - 1) // 2
    n_cell = int(departures.sizes["cell"])
    ordered = departures.transpose("time", "cell")
    yearly = np.full((years.size, n_cell), np.nan, dtype=np.float32)
    for start in range(0, n_cell, CELL_CHUNK):
        stop = min(start + CELL_CHUNK, n_cell)
        print(f"{metric_name}: cells {start}-{stop} of {n_cell}")
        block = np.asarray(ordered.isel(cell=slice(start, stop)).values, dtype=np.float64)
        yearly[:, start:stop] = _yearly_values(block, positive, kind, row_year, years, half)
    cell = ("cell",)
    coords = {
        "year": years,
        "latitude": (cell, np.asarray(departures.latitude.values, dtype=np.float64)),
        "longitude": (cell, np.asarray(departures.longitude.values, dtype=np.float64)),
        "latitude_axis": ("latitude_axis", np.asarray(departures.attrs["latitude_axis"])),
        "longitude_axis": ("longitude_axis", np.asarray(departures.attrs["longitude_axis"])),
    }
    variable = (("year", "cell"), yearly, METRIC_ATTRS[metric_name])
    return xr.Dataset({metric_name: variable}, coords=coords, attrs={"metric_name": metric_name})


def _open_spell_metric(path, metric_name):
    """Open one saved spell metric and keep the source grid axes on the variable."""
    print("Reading saved file:", path)
    with xr.open_dataset(path) as opened:
        dataset = opened.load()
    variable = dataset[metric_name]
    variable.attrs["latitude_axis"] = np.asarray(dataset["latitude_axis"].values)
    variable.attrs["longitude_axis"] = np.asarray(dataset["longitude_axis"].values)
    result = variable.to_dataset()
    result.attrs["metric_name"] = metric_name
    return result


def spell_metrics(
    departures,
    data_source,
    departure_source,
    detrending_scale,
    metric_name,
    test_box_degrees=None,
):
    """Return one yearly spell metric, reading or writing its NetCDF file.

    The file is ``output/spell_metrics/{data_source}_{departure_source}_{metric_name}_{detrending_scale}.nc``,
    with ``_test_box<degrees>deg`` before the extension for a test subset. The result
    has the same form as ``extreme_metrics`` gives, with dimensions (year, cell).
    """
    check_land_cells(departures, "spell_metrics")
    if metric_name not in SPELL_METRICS:
        raise ValueError(f"Unknown spell metric: {metric_name}")
    path = _spell_path(
        data_source,
        departure_source,
        detrending_scale,
        metric_name,
        test_box_degrees,
    )
    if not path.exists():
        dataset = _compute_spell_metric(departures, detrending_scale, metric_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Saving file:", path)
        dataset.to_netcdf(path)
    return _open_spell_metric(path, metric_name)
