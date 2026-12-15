"""Same-sign duration, degree-days, and the departure on the day.

A warm day has a positive departure and a cold day has a negative departure.
Each value is missing on days of the other sign. The window weights are the
unnormalized tricube of ``detrending_scale`` steps, with the center day equal
to 1. Duration and degree-days sum those weights over the consecutive same-sign
days that contain the day and fall inside the window.

Two in-between versions change one thing at a time. ``*_sign_flat`` and ``*_dd_flat``
keep the window and the run boundaries but give every day in the window the weight 1.
``*_run_len`` and ``*_run_dd`` use the whole run, with no window and no weights: every
day of a run gets the length (or the sum of the departures) of its full run.

The excess fraction of warm days is not a same-sign measure. It is one value on
every day: 2f - 1, with f the window-weighted share of warm days around the day.
"""

from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from scripts.dataset_summary import _time_days
from scripts.loess_fit import neighborhood_steps
from scripts.seasonal_cycle import _complete_years
from scripts.weighted_mean import check_land_cells, tricube_weights, weighted_mean_baseline

CHUNK_CELLS = 4000
TIME_CHUNK = 365
OUTPUT_DIR = Path(
    "/Users/duanlei/Desktop/File/Research/Github_local/DataCenter"
    "/extreme_departures/output"
)
METRIC_NAMES = (
    "warm_sign",
    "warm_dd",
    "warm_day",
    "cold_sign",
    "cold_dd",
    "cold_day",
    "warm_excess",
    "warm_sign_flat",
    "warm_dd_flat",
    "warm_run_len",
    "warm_run_dd",
    "cold_sign_flat",
    "cold_dd_flat",
    "cold_run_len",
    "cold_run_dd",
)
METRIC_ATTRS = {
    "warm_sign": {
        "units": "weighted days",
        "long_name": "Length of the consecutive warm days that contain this day",
    },
    "cold_sign": {
        "units": "weighted days",
        "long_name": "Length of the consecutive cold days that contain this day",
    },
    "warm_dd": {
        "units": "K day",
        "long_name": "Sum of weighted warm departures over that run",
    },
    "cold_dd": {
        "units": "K day",
        "long_name": "Sum of weighted cold departures over that run",
    },
    "warm_day": {
        "units": "K",
        "long_name": "Departure on the warm day",
    },
    "cold_day": {
        "units": "K",
        "long_name": "Departure on the cold day",
    },
    "warm_excess": {
        "units": "1",
        "long_name": "Excess fraction of warm days, 2f - 1, f the window-weighted share of warm days",
    },
}
# the main metric that each in-between metric is compared with
VARIANT_COUNTERPART = {}
for _side in ("warm", "cold"):
    VARIANT_COUNTERPART[f"{_side}_sign_flat"] = f"{_side}_sign"
    VARIANT_COUNTERPART[f"{_side}_dd_flat"] = f"{_side}_dd"
    VARIANT_COUNTERPART[f"{_side}_run_len"] = f"{_side}_sign"
    VARIANT_COUNTERPART[f"{_side}_run_dd"] = f"{_side}_dd"
    METRIC_ATTRS[f"{_side}_sign_flat"] = {
        "units": "days in run",
        "long_name": f"Days of the {_side} run that contains this day, inside the window, all weights 1",
    }
    METRIC_ATTRS[f"{_side}_dd_flat"] = {
        "units": "K day",
        "long_name": f"Sum of {_side} departures over that run inside the window, all weights 1",
    }
    METRIC_ATTRS[f"{_side}_run_len"] = {
        "units": "days in run",
        "long_name": f"Length of the whole {_side} run that contains this day",
    }
    METRIC_ATTRS[f"{_side}_run_dd"] = {
        "units": "K day",
        "long_name": f"Sum of the departures over the whole {_side} run that contains this day",
    }


def _metric_path(
    data_source,
    departure_source,
    detrending_scale,
    metric_name,
    test_box_degrees=None,
):
    """Return the saved file for one metric."""
    folder = OUTPUT_DIR / "extreme_metrics"
    suffix = f"_test_box{test_box_degrees:g}deg" if test_box_degrees else ""
    name = (
        f"{data_source}_{departure_source}_{metric_name}_"
        f"{detrending_scale}{suffix}.nc"
    )
    return folder / name


def _selected_days(values, positive):
    """Return the warm days, or the cold days. Missing and zero days are left out."""
    if positive:
        return values > 0
    return values < 0


def run_numbers(selected):
    """Return the first day of each run and the run number of every day, along time for each cell.

    ``selected`` (time, cell) marks the days that count. Runs are numbered 1, 2, ... in
    time order; a day that is not selected carries the number of the run before it.
    """
    day_before = np.vstack([np.zeros((1, selected.shape[1]), bool), selected[:-1]])
    first_day = selected & ~day_before
    return first_day, np.cumsum(first_day, axis=0, dtype=np.int32)


def _whole_runs(values, positive, degree_days):
    """Return, on each selected day, the length (or the sum of the departures) of its whole run."""
    selected = _selected_days(values, positive)
    _, run_number = run_numbers(selected)
    result = np.full(values.shape, np.nan, dtype=np.float32)
    for cell in range(values.shape[1]):
        chosen = selected[:, cell]
        numbers = run_number[chosen, cell]
        weights = values[chosen, cell] if degree_days else None
        result[chosen, cell] = np.bincount(numbers, weights=weights)[numbers]
    return result


def _run_sums(values, width, positive, degree_days, weighted=True):
    """Sum tricube weights, and weight times departure, over each same-sign run.

    With ``weighted=False`` every weight is 1, and the window and the runs stay the same.

    ``values`` has shape (time, cell). A neighbor is included only when every
    day from the center through that neighbor has the selected sign. Offsets
    outside the record are left out, and the remaining weights are not
    renormalized.
    """
    selected = _selected_days(values, positive)
    weights = tricube_weights(width)
    if not weighted:
        weights = np.ones_like(weights)
    half = (int(weights.size) - 1) // 2
    n_time, n_cell = values.shape
    prefix = np.zeros((n_time + 1, n_cell), dtype=np.int32)
    np.cumsum(np.logical_not(selected), axis=0, out=prefix[1:])
    total_weight = np.zeros((n_time, n_cell), dtype=np.float64)
    total_weighted = np.zeros((n_time, n_cell), dtype=np.float64) if degree_days else None
    for offset, weight in enumerate(weights):
        step = offset - half
        if step >= 0:
            end = n_time - step
            if end <= 0:
                continue
            clear = prefix[1 + step : 1 + step + end] - prefix[:end] == 0
            total_weight[:end] += weight * clear
            if degree_days:
                departures = np.where(clear, values[step : step + end], 0.0)
                total_weighted[:end] += weight * departures
        else:
            start = -step
            if start >= n_time:
                continue
            length = n_time - start
            clear = prefix[start + 1 :] - prefix[:length] == 0
            total_weight[start:] += weight * clear
            if degree_days:
                departures = np.where(clear, values[:length], 0.0)
                total_weighted[start:] += weight * departures
    return selected, total_weight, total_weighted


def _warm_excess(values, width):
    """Return 2f - 1, with f the window-weighted share of warm days around each day."""
    share = weighted_mean_baseline((values > 0).astype(np.float64), width)
    return np.where(np.isfinite(values), 2.0 * share - 1.0, np.nan).astype(np.float32)


def block_metric(values, width, metric_name):
    """Return one metric for departures shaped (time, cell)."""
    if metric_name == "warm_excess":
        return _warm_excess(values, width)
    positive = metric_name.startswith("warm")
    kind = metric_name.split("_", 1)[1]  # sign, dd, day, sign_flat, dd_flat, run_len or run_dd
    result = np.full(values.shape, np.nan, dtype=np.float32)
    if kind == "day":
        selected = _selected_days(values, positive)
        result[selected] = values[selected]
        return result
    if kind.startswith("run"):
        return _whole_runs(values, positive, degree_days=kind == "run_dd")
    degree_days = kind.startswith("dd")
    selected, total_weight, total_weighted = _run_sums(
        values,
        width,
        positive,
        degree_days,
        weighted=not kind.endswith("flat"),
    )
    result[selected] = (total_weighted if degree_days else total_weight)[selected]
    return result


def _create_metric_file(path, series, width, detrending_scale, metric_name, data_source, departure_source):
    """Create one metric file and return it with its data variable."""
    n_time = int(series.sizes["time"])
    n_cell = int(series.sizes["cell"])
    lat_axis = np.asarray(series.attrs["latitude_axis"])
    lon_axis = np.asarray(series.attrs["longitude_axis"])
    dataset = netCDF4.Dataset(path, "w", format="NETCDF4")
    dataset.createDimension("time", n_time)
    dataset.createDimension("cell", n_cell)
    dataset.createDimension("latitude_axis", lat_axis.size)
    dataset.createDimension("longitude_axis", lon_axis.size)
    dataset.setncattr("metric_name", metric_name)
    dataset.setncattr("data_source", data_source)
    dataset.setncattr("departure_source", departure_source)
    time_var = dataset.createVariable("time", "f8", ("time",))
    time_var.units = "days since 1960-01-01"
    time_var.calendar = "proleptic_gregorian"
    time_var[:] = _time_days(series.time.values)
    for coordinate in ("latitude", "longitude"):
        variable = dataset.createVariable(coordinate, "f8", ("cell",))
        variable[:] = np.asarray(series[coordinate].values)
    for axis_name, axis_values in (("latitude_axis", lat_axis), ("longitude_axis", lon_axis)):
        variable = dataset.createVariable(axis_name, "f8", (axis_name,))
        variable[:] = axis_values
    attrs = METRIC_ATTRS[metric_name]
    metric = dataset.createVariable(
        metric_name,
        "f4",
        ("time", "cell"),
        fill_value=False,
        chunksizes=(min(TIME_CHUNK, n_time), min(CHUNK_CELLS, n_cell)),
    )
    metric.units = attrs["units"]
    metric.long_name = attrs["long_name"]
    metric.coordinates = "latitude longitude"
    metric.detrending_scale = str(detrending_scale)
    metric.window_steps = min(n_time, width)
    metric.tricube_bandwidth = (width + 1) / 2.0
    return dataset, metric


def _write_metric(path, series, detrending_scale, metric_name, data_source, departure_source):
    """Write one metric, one block of cells at a time."""
    width = neighborhood_steps(detrending_scale)
    path = Path(path)
    n_cell = int(series.sizes["cell"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    dataset, metric = _create_metric_file(
        temporary,
        series,
        width,
        detrending_scale,
        metric_name,
        data_source,
        departure_source,
    )
    ordered = series.transpose("time", "cell")
    try:
        for start in range(0, n_cell, CHUNK_CELLS):
            stop = min(start + CHUNK_CELLS, n_cell)
            print(f"{metric_name}: cells {start}-{stop} of {n_cell}")
            raw = np.asarray(ordered.isel(cell=slice(start, stop)).values, dtype=np.float64)
            metric[:, start:stop] = block_metric(raw, width, metric_name)
            del raw
    finally:
        dataset.close()
    print("Saving file:", path)
    temporary.replace(path)


def _open_metric(path, metric_name):
    """Open one saved metric and keep the source grid axes on the variable."""
    print("Reading saved file:", path)
    dataset = xr.open_dataset(path, chunks={})
    variable = dataset[metric_name]
    variable.attrs["latitude_axis"] = np.asarray(dataset["latitude_axis"].values)
    variable.attrs["longitude_axis"] = np.asarray(dataset["longitude_axis"].values)
    result = variable.to_dataset()
    result.attrs["metric_name"] = metric_name
    return result


def extreme_metrics(
    departures,
    data_source,
    departure_source,
    detrending_scale,
    metric_name,
    test_box_degrees=None,
):
    """Return one metric, reading or writing its NetCDF file.

    The metric is a same-sign measure (``warm_sign``, ``warm_dd``, ``warm_day``, the
    in-between ``*_sign_flat``, ``*_dd_flat``, ``*_run_len``, ``*_run_dd``, and the cold
    versions) or the excess fraction of warm days (``warm_excess``).

    The file is ``output/extreme_metrics/{data_source}_{departure_source}_{metric_name}_{detrending_scale}.nc``.
    A test subset with one cell per box is written with ``_test_box<degrees>deg``
    before the extension, so it is never reused as a full run.
    """
    check_land_cells(departures, "extreme_metrics")
    _complete_years(departures.time)  # every year has 365 days, so neighbouring rows are neighbouring days
    if metric_name not in METRIC_NAMES:
        raise ValueError(f"Unknown metric: {metric_name}")
    if not data_source:
        raise ValueError("extreme_metrics needs a data_source.")
    path = _metric_path(
        data_source,
        departure_source,
        detrending_scale,
        metric_name,
        test_box_degrees,
    )
    if not path.exists():
        _write_metric(
            path,
            departures,
            detrending_scale,
            metric_name,
            data_source,
            departure_source,
        )
    return _open_metric(path, metric_name)
