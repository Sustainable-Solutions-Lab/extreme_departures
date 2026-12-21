"""Run measures of warm and cold spells, and the excess of warm days (Ken Caldeira's definitions).

The window is used only to compute the departures r. These measures use no window and
no weights. A warm day has r > 0 and a cold day has r < 0; a run is a stretch of
consecutive days of the same sign. Every day of a run gets the value of the whole run,
and the other days are missing. The metric names are ``ws_*`` (warm spell) and ``cs_*``
(cold spell):

- ``*_day``: the length of the run, in days.
- ``*_degreeDay``: the sum of r over the run, in K day (negative for cold).
- ``*_degree``: the mean of r over the run, in K, so that ``_day`` x ``_degree`` = ``_degreeDay``.
- ``ws_excess``: sign(r) on every day, +1 warm and -1 cold. Its mean over any days is
  2f - 1, with f the share of warm days. There is only a warm version.
"""

from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from scripts.dataset_summary import _time_days
from scripts.loess_fit import neighborhood_steps
from scripts.seasonal_cycle import _complete_years
from scripts.weighted_mean import check_land_cells

CHUNK_CELLS = 4000
TIME_CHUNK = 365
OUTPUT_DIR = Path(
    "/Users/duanlei/Desktop/File/Research/Github_local/DataCenter"
    "/extreme_departures/output"
)
SIDE_WORD = {"ws": "warm", "cs": "cold"}
METRIC_NAMES = tuple(f"{side}_{kind}" for side in SIDE_WORD for kind in ("day", "degreeDay", "degree")) + (
    "ws_excess",
)
METRIC_ATTRS = {"ws_excess": {
    "units": "1",
    "long_name": "Excess of warm days: sign of the departure, +1 warm and -1 cold (mean is 2f - 1)",
}}
for _side, _word in SIDE_WORD.items():
    METRIC_ATTRS[f"{_side}_day"] = {
        "units": "days",
        "long_name": f"Length of the whole {_word} run that contains this day",
    }
    METRIC_ATTRS[f"{_side}_degreeDay"] = {
        "units": "K day",
        "long_name": f"Sum of the departures over the whole {_word} run that contains this day",
    }
    METRIC_ATTRS[f"{_side}_degree"] = {
        "units": "K",
        "long_name": f"Mean departure over the whole {_word} run that contains this day",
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


def run_numbers(selected):
    """Return the first day of each run and the run number of every day, along time for each cell.

    ``selected`` (time, cell) marks the days that count. Runs are numbered 1, 2, ... in
    time order; a day that is not selected carries the number of the run before it.
    """
    day_before = np.vstack([np.zeros((1, selected.shape[1]), bool), selected[:-1]])
    first_day = selected & ~day_before
    return first_day, np.cumsum(first_day, axis=0, dtype=np.int32)


def _whole_runs(values, positive):
    """Return the length, and the sum of the departures, of the whole run on each of its days.

    Both are (time, cell), missing on days that are not warm (``positive``) or cold.
    A run ends at the first day of another sign (or zero, or missing) or at the end of the record.
    """
    selected = values > 0 if positive else values < 0
    _, run_number = run_numbers(selected)
    length = np.full(values.shape, np.nan, dtype=np.float32)
    total = np.full(values.shape, np.nan, dtype=np.float32)
    for cell in range(values.shape[1]):
        chosen = selected[:, cell]
        numbers = run_number[chosen, cell]
        length[chosen, cell] = np.bincount(numbers)[numbers]
        total[chosen, cell] = np.bincount(numbers, weights=values[chosen, cell])[numbers]
    return length, total


def block_metric(values, metric_name):
    """Return one metric for departures shaped (time, cell)."""
    if metric_name == "ws_excess":
        return np.sign(values).astype(np.float32)  # missing stays missing
    side, kind = metric_name.split("_")
    length, total = _whole_runs(values, positive=side == "ws")
    return {"day": length, "degreeDay": total, "degree": total / length}[kind]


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
            metric[:, start:stop] = block_metric(raw, metric_name)
            del raw
    finally:
        dataset.close()
    print("Saving file:", path)
    temporary.replace(path)


def _open_metric(path, metric_name):
    """Open one saved metric and keep the source grid axes on the variable."""
    print("Reading saved file:", path)
    # units "days" would otherwise make xarray decode the run lengths as time differences
    dataset = xr.open_dataset(path, chunks={}, decode_timedelta=False)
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

    ``metric_name`` is one of ``METRIC_NAMES``. The file is
    ``output/extreme_metrics/{data_source}_{departure_source}_{metric_name}_{detrending_scale}.nc``.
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
