"""Tricube-weighted moving mean, with the window truncated at the ends.

The weights match the colleague's kernel: every step in an odd window of length
N has positive weight, with bandwidth (N + 1) / 2. The baseline at each step is
the weighted mean of that window. Near either end, only the part of the window
inside the record is used, and those weights are renormalized.

The departures of a (time, cell) land series are written one block of cells
at a time, so the full series is never held in memory.
"""

from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr
from scipy.signal import fftconvolve

from scripts.dataset_summary import _time_days
from scripts.loess_fit import neighborhood_steps

CHUNK_CELLS = 4000
TIME_CHUNK = 365


def tricube_weights(width):
    """Return unnormalized tricube weights for an odd window of ``width`` steps."""
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)):
        raise ValueError(
            "width must be a positive odd integer, such as 31: "
            f"{width}"
        )
    count = int(width)
    if count < 1 or count % 2 == 0:
        raise ValueError(
            "width must be a positive odd integer, such as 31: "
            f"{width}"
        )
    half = (count - 1) // 2
    bandwidth = (count + 1) / 2.0
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    return (1.0 - np.abs(offsets / bandwidth) ** 3) ** 3


def _edge_matrices(weights):
    """Return normalized weights for the truncated start and end of a long record."""
    width = int(weights.size)
    half = (width - 1) // 2
    left = np.zeros((half, width), dtype=np.float64)
    right = np.zeros((half, width), dtype=np.float64)
    for target in range(half):
        start_row = weights[half - target :]
        left[target, : start_row.size] = start_row / start_row.sum()
        end_row = weights[: width - 1 - target]
        right[target, 1 + target :] = end_row / end_row.sum()
    return left, right


def _truncated_mean(values, weights):
    """Weighted mean at every step when the record is shorter than the window."""
    n_time = values.shape[0]
    width = int(weights.size)
    half = (width - 1) // 2
    baseline = np.empty(values.shape, dtype=np.float64)
    for target in range(n_time):
        start = max(0, target - half)
        stop = min(n_time, target + half + 1)
        row = weights[start - target + half : stop - target + half]
        row = row / row.sum()
        baseline[target] = row @ values[start:stop]
    return baseline


def weighted_mean_baseline(values, width):
    """Return the tricube-weighted moving mean of columns shaped (time, cells)."""
    values = np.asarray(values, dtype=np.float64)
    weights = tricube_weights(width)
    n_time = values.shape[0]
    if n_time < int(weights.size):
        return _truncated_mean(values, weights)
    half = (int(weights.size) - 1) // 2
    kernel = weights / weights.sum()
    left, right = _edge_matrices(weights)
    baseline = np.empty(values.shape, dtype=np.float64)
    n_cells = values.shape[1]
    for start in range(0, n_cells, CHUNK_CELLS):
        stop = start + CHUNK_CELLS
        chunk = values[:, start:stop]
        interior = fftconvolve(chunk, kernel[:, None], mode="valid")
        baseline[:half, start:stop] = left @ chunk[: int(weights.size)]
        baseline[half : n_time - half, start:stop] = interior
        baseline[n_time - half :, start:stop] = right @ chunk[-int(weights.size) :]
    return baseline


def check_land_cells(series, caller):
    """Raise unless the input is a (time, cell) land series with its source axes."""
    if not isinstance(series, xr.DataArray):
        raise TypeError(f"{caller} expects an xarray.DataArray")
    if set(series.dims) != {"time", "cell"}:
        raise ValueError(f"{caller} expects dimensions (time, cell).")
    for name in ("latitude_axis", "longitude_axis"):
        if name not in series.attrs:
            raise ValueError(f"The land series is missing {name}.")


def _block_departures(raw, width):
    """Return raw minus the weighted mean for complete columns; others stay missing."""
    result = np.full(raw.shape, np.nan, dtype=np.float32)
    complete = np.isfinite(raw).all(axis=0)
    if complete.any():
        values = raw[:, complete].astype(np.float64)
        result[:, complete] = values - weighted_mean_baseline(values, width)
    return result


def _create_departure_file(path, series, width, detrending_scale, name, long_name):
    """Create the departures file and return it with its departure variable."""
    n_time = int(series.sizes["time"])
    n_cell = int(series.sizes["cell"])
    lat_axis = np.asarray(series.attrs["latitude_axis"])
    lon_axis = np.asarray(series.attrs["longitude_axis"])
    dataset = netCDF4.Dataset(path, "w", format="NETCDF4")
    dataset.createDimension("time", n_time)
    dataset.createDimension("cell", n_cell)
    dataset.createDimension("latitude_axis", lat_axis.size)
    dataset.createDimension("longitude_axis", lon_axis.size)
    time_var = dataset.createVariable("time", "f8", ("time",))
    time_var.units = "days since 1960-01-01"
    time_var.calendar = "proleptic_gregorian"
    time_var[:] = _time_days(series.time.values)
    for coordinate in ("latitude", "longitude"):
        variable = dataset.createVariable(coordinate, "f8", ("cell",))
        variable[:] = np.asarray(series[coordinate].values)
    for axis_name, values in (("latitude_axis", lat_axis), ("longitude_axis", lon_axis)):
        variable = dataset.createVariable(axis_name, "f8", (axis_name,))
        variable[:] = values
    departures = dataset.createVariable(
        name,
        "f4",
        ("time", "cell"),
        fill_value=False,
        chunksizes=(min(TIME_CHUNK, n_time), min(CHUNK_CELLS, n_cell)),
    )
    departures.units = "K"
    departures.coordinates = "latitude longitude"
    departures.long_name = long_name
    departures.detrend_method = "tricube weighted mean"
    departures.detrending_scale = str(detrending_scale)
    departures.window_steps = min(n_time, width)
    departures.tricube_bandwidth = (width + 1) / 2.0
    return dataset, departures


def write_weighted_mean_departures(path, series, detrending_scale, name, long_name):
    """Write series minus its tricube-weighted moving mean, one block of cells at a time.

    ``series`` is a (time, cell) land series. Each block of cells is read with
    every day, fitted, and written as float32 before the next block. The file
    is written as ``*.partial`` and renamed only when every block is done.
    """
    check_land_cells(series, "write_weighted_mean_departures")
    width = neighborhood_steps(detrending_scale)
    path = Path(path)
    n_cell = int(series.sizes["cell"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    dataset, departures = _create_departure_file(
        temporary, series, width, detrending_scale, name, long_name
    )
    ordered = series.transpose("time", "cell")
    try:
        for start in range(0, n_cell, CHUNK_CELLS):
            stop = min(start + CHUNK_CELLS, n_cell)
            print(f"Detrending cells {start}-{stop} of {n_cell}")
            raw = np.asarray(ordered.isel(cell=slice(start, stop)).values)
            departures[:, start:stop] = _block_departures(raw, width)
            del raw
    finally:
        dataset.close()
    print("Saving file:", path)
    temporary.replace(path)


def open_departures(path, name):
    """Open saved departures lazily, split along the file's chunks."""
    print("Reading saved file:", path)
    dataset = xr.open_dataset(path, chunks={})
    departures = dataset[name]
    departures.attrs["latitude_axis"] = np.asarray(dataset["latitude_axis"].values)
    departures.attrs["longitude_axis"] = np.asarray(dataset["longitude_axis"].values)
    return departures


def baseline_from_departures(series, departures, name):
    """Return series minus departures without loading either one."""
    ordered = series.transpose("time", "cell").chunk({"time": -1, "cell": CHUNK_CELLS})
    baseline = ordered - departures.chunk({"time": -1, "cell": CHUNK_CELLS})
    baseline.name = name
    baseline.attrs = {
        "units": "K",
        "long_name": "Tricube-weighted moving mean",
        "latitude_axis": departures.attrs["latitude_axis"],
        "longitude_axis": departures.attrs["longitude_axis"],
    }
    return baseline
