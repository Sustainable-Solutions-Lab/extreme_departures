"""Summarize daily temperature, and build, save, open, and restore land cells.

Land cells are grid cells with a land fraction above 0 that are finite on
every day. They are stored as a (time, cell) list with the source latitude and
longitude axes, together with the daily global mean of the full grid.
"""

from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr


def summarize_dataset(dataset):
    """Print the time span and the spatial coverage.

    A latitude-longitude grid reports the size of each axis. A land-cell list
    reports the number of kept cells and the range of their coordinates.
    """
    print(f"start: {np.datetime_as_string(dataset.time.values[0], unit='D')}")
    print(f"end: {np.datetime_as_string(dataset.time.values[-1], unit='D')}")
    print(f"n_years: {len(np.unique(dataset.time.dt.year.values))}")
    print(f"n_months: {len(np.unique(dataset.time.dt.strftime('%Y-%m').values))}")
    print(f"n_days: {dataset.sizes['time']}")
    if "cell" in dataset.dims:
        print(f"n_cells: {dataset.sizes['cell']}")
        print(
            "latitude: "
            f"{float(dataset.latitude.min())} to {float(dataset.latitude.max())}"
        )
        print(
            "longitude: "
            f"{float(dataset.longitude.min())} to {float(dataset.longitude.max())}"
        )
        return
    print(
        "latitude: "
        f"{float(dataset.latitude.min())} to {float(dataset.latitude.max())}, "
        f"n={dataset.sizes['latitude']}"
    )
    print(
        "longitude: "
        f"{float(dataset.longitude.min())} to {float(dataset.longitude.max())}, "
        f"n={dataset.sizes['longitude']}"
    )


def _align_land_fraction(temperature, land_fraction):
    """Return the land fraction in the same latitude and longitude order."""
    land_fraction = land_fraction.transpose("latitude", "longitude")
    same_shape = (
        land_fraction.sizes["latitude"] == temperature.sizes["latitude"]
        and land_fraction.sizes["longitude"] == temperature.sizes["longitude"]
    )
    if not same_shape:
        raise ValueError("Land fraction grid does not match temperature.")
    same_coordinates = np.allclose(
        land_fraction.latitude.values, temperature.latitude.values
    ) and np.allclose(
        land_fraction.longitude.values, temperature.longitude.values
    )
    if not same_coordinates:
        raise ValueError("Land fraction coordinates do not match temperature.")
    return land_fraction


def _land_targets(temperature, land_fraction):
    """Return land-cell positions and the full source axes."""
    land_fraction = _align_land_fraction(temperature, land_fraction)
    lat_index, lon_index = np.nonzero(np.asarray(land_fraction.values) > 0)
    if lat_index.size == 0:
        raise ValueError("No cell has a land fraction above 0.")
    latitude = np.asarray(temperature.latitude.values)[lat_index]
    longitude = np.asarray(temperature.longitude.values)[lon_index]
    print(f"land cells: {lat_index.size}")
    return (
        lat_index,
        lon_index,
        latitude,
        longitude,
        np.asarray(temperature.latitude.values),
        np.asarray(temperature.longitude.values),
    )


def _daily_global_mean(values, latitude):
    """Return the daily cosine-latitude weighted mean of a (day, lat, lon) array.

    Missing cells are left out of the sum and the weight. A day with no finite
    cell is missing.
    """
    weights = np.cos(np.deg2rad(np.asarray(latitude, dtype=np.float64)))
    row_sum = np.nansum(values, axis=2, dtype=np.float64)
    row_count = np.isfinite(values).sum(axis=2)
    total = row_sum @ weights
    weight = row_count @ weights
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight > 0, total / weight, np.nan)


def _axis_values(cells, name):
    """Return one source axis stored on the land-cell array."""
    if name in cells.attrs:
        return np.asarray(cells.attrs[name])
    if name in cells.coords:
        return np.asarray(cells.coords[name].values)
    raise ValueError(f"Land cells are missing {name}.")


def _axis_index(axis, values):
    """Return the position of each value on a source axis."""
    order = np.argsort(axis, kind="mergesort")
    sorted_axis = axis[order]
    right = np.searchsorted(sorted_axis, values, side="left")
    right = np.clip(right, 0, sorted_axis.size - 1)
    left = np.clip(right - 1, 0, sorted_axis.size - 1)
    choose_left = np.abs(sorted_axis[left] - values) <= np.abs(sorted_axis[right] - values)
    matched = order[np.where(choose_left, left, right)]
    if not np.allclose(axis[matched], values):
        raise ValueError("A land cell coordinate is not on the source axis.")
    return matched


def land_cells_to_grid(cells):
    """Place land cells back on the source latitude-longitude grid.

    Ocean cells are missing. Latitude and longitude keep the stored axis
    order. Pass the field to be drawn; passing every day rebuilds the full cube.
    """
    if "cell" not in cells.dims:
        raise ValueError("land_cells_to_grid expects a cell dimension.")
    latitude = _axis_values(cells, "latitude_axis")
    longitude = _axis_values(cells, "longitude_axis")
    lat_index = _axis_index(latitude, np.asarray(cells.latitude.values))
    lon_index = _axis_index(longitude, np.asarray(cells.longitude.values))

    other_dims = [dim for dim in cells.dims if dim != "cell"]
    ordered = cells.transpose(*other_dims, "cell")
    values = np.asarray(ordered.values)
    dtype = values.dtype if np.issubdtype(values.dtype, np.floating) else np.float32
    values = np.asarray(values, dtype=dtype)
    grid = np.full(values.shape[:-1] + (latitude.size, longitude.size), np.nan, dtype=dtype)
    grid.reshape(-1, latitude.size, longitude.size)[:, lat_index, lon_index] = values.reshape(
        -1, values.shape[-1]
    )
    coords = {dim: ordered.coords[dim] for dim in other_dims if dim in ordered.coords}
    coords["latitude"] = ("latitude", latitude)
    coords["longitude"] = ("longitude", longitude)
    attrs = {
        key: value
        for key, value in cells.attrs.items()
        if key not in ("latitude_axis", "longitude_axis")
    }
    return xr.DataArray(
        grid,
        dims=other_dims + ["latitude", "longitude"],
        coords=coords,
        name=cells.name,
        attrs=attrs,
    )


def _time_days(time):
    """Return days since 1960-01-01 for a datetime64 time axis."""
    origin = np.datetime64("1960-01-01")
    return (np.asarray(time) - origin) / np.timedelta64(1, "D")


def _create_land_file(path, n_time, n_cell, latitude, longitude, lat_axis, lon_axis):
    """Create a land-cell file and return the dataset and temperature variable."""
    dataset = netCDF4.Dataset(path, "w", format="NETCDF4")
    dataset.createDimension("time", n_time)
    dataset.createDimension("cell", n_cell)
    dataset.createDimension("latitude_axis", lat_axis.size)
    dataset.createDimension("longitude_axis", lon_axis.size)
    time_var = dataset.createVariable("time", "f8", ("time",))
    time_var.units = "days since 1960-01-01"
    time_var.calendar = "proleptic_gregorian"
    cell_lat = dataset.createVariable("latitude", "f8", ("cell",))
    cell_lon = dataset.createVariable("longitude", "f8", ("cell",))
    cell_lat[:] = latitude
    cell_lon[:] = longitude
    axis_lat = dataset.createVariable("latitude_axis", "f8", ("latitude_axis",))
    axis_lon = dataset.createVariable("longitude_axis", "f8", ("longitude_axis",))
    axis_lat[:] = lat_axis
    axis_lon[:] = lon_axis
    # No fill: every row is written before the file is renamed into place.
    tavg = dataset.createVariable("tavg", "f4", ("time", "cell"), fill_value=False)
    tavg.units = "K"
    tavg.coordinates = "latitude longitude"
    tavg.selection = "land fraction > 0 and finite at every time"
    return dataset, time_var, tavg


def save_land_cells(path, temperature, land_fraction):
    """Write land cells and the global mean from one read of each year.

    Each year is loaded once. The global mean uses every finite cell, including
    ocean, and the land cells are copied from that same year. The year is then
    dropped. Cells that are not finite on every day are left out of the final
    file.
    """
    path = Path(path)
    temperature = temperature.transpose("time", "latitude", "longitude")
    lat_index, lon_index, latitude, longitude, lat_axis, lon_axis = _land_targets(
        temperature, land_fraction
    )
    temporary = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    if temporary.exists():
        temporary.unlink()
    n_time = int(temperature.sizes["time"])
    dataset, time_var, tavg_var = _create_land_file(
        temporary, n_time, lat_index.size, latitude, longitude, lat_axis, lon_axis
    )
    complete = np.ones(lat_index.size, dtype=bool)
    time_parts = []
    means = []
    offset = 0
    try:
        years = np.unique(temperature.time.dt.year.values)
        for year in years:
            print("Year:", int(year))
            this_year = temperature.sel(time=temperature.time.dt.year == year)
            year_time = np.asarray(this_year.time.values)
            values = np.asarray(this_year.values, dtype=np.float32)
            del this_year
            means.append(_daily_global_mean(values, lat_axis))
            land = np.ascontiguousarray(values[:, lat_index, lon_index])
            del values
            complete &= np.isfinite(land).all(axis=0)
            n_days = land.shape[0]
            tavg_var[offset : offset + n_days, :] = land
            time_parts.append(year_time)
            offset += n_days
            del land
        if offset != n_time:
            raise ValueError("Land-cell years do not cover the full time axis.")
        if not complete.any():
            raise ValueError("No land cell is finite at every time.")
        full_time = np.concatenate(time_parts)
        global_mean = xr.DataArray(
            np.concatenate(means),
            dims="time",
            coords={"time": full_time},
            name="global_mean_temperature",
            attrs={"units": "K", "long_name": "Area-weighted global mean temperature"},
        )
        kept = np.flatnonzero(complete)
        if kept.size == lat_index.size:
            time_var[:] = _time_days(full_time)
            _write_global_mean(dataset, global_mean, full_time)
    finally:
        if dataset.isopen():
            dataset.close()
    if kept.size == lat_index.size:
        print("Saving file:", path)
        temporary.replace(path)
        print(f"kept cells: {kept.size}")
        return

    filtered = path.with_name(path.name + ".filtered")
    if filtered.exists():
        filtered.unlink()
    _copy_complete_cells(
        temporary,
        filtered,
        kept,
        latitude[kept],
        longitude[kept],
        lat_axis,
        lon_axis,
        full_time,
        global_mean,
    )
    temporary.unlink()
    print("Saving file:", path)
    filtered.replace(path)
    print(f"kept cells: {kept.size}")


def _write_global_mean(dataset, global_mean, full_time):
    """Write the daily global mean on the same time axis as the land cells."""
    aligned = global_mean.sel(time=full_time)
    values = dataset.createVariable("global_mean_temperature", "f8", ("time",))
    values.units = "K"
    values[:] = np.asarray(aligned.values, dtype=np.float64)


def _copy_complete_cells(
    source_path,
    destination,
    kept,
    latitude,
    longitude,
    lat_axis,
    lon_axis,
    full_time,
    global_mean,
):
    """Copy only the complete land cells into a new file."""
    source = netCDF4.Dataset(source_path, "r")
    dataset, time_var, tavg_var = _create_land_file(
        destination,
        full_time.size,
        kept.size,
        latitude,
        longitude,
        lat_axis,
        lon_axis,
    )
    try:
        block = 365
        for start in range(0, full_time.size, block):
            stop = min(start + block, full_time.size)
            tavg_var[start:stop, :] = source["tavg"][start:stop, kept]
        time_var[:] = _time_days(full_time)
        _write_global_mean(dataset, global_mean, full_time)
    finally:
        dataset.close()
        source.close()


def open_land_dataset(path):
    """Return the saved land cells and the global mean."""
    print("Reading saved file:", path)
    dataset = xr.open_dataset(path)
    temperature = dataset["tavg"]
    temperature.attrs["latitude_axis"] = np.asarray(dataset["latitude_axis"].values)
    temperature.attrs["longitude_axis"] = np.asarray(dataset["longitude_axis"].values)
    return temperature, dataset["global_mean_temperature"]


def filter_data(data):
    """Mask grid cells that are not finite at every time.

    The time, latitude, and longitude dimensions stay the same. A cell that
    fails has all of its time steps set to NaN.
    """
    if isinstance(data, xr.DataArray):
        complete = np.isfinite(data).all(dim="time")
        return data.where(complete)

    complete = None
    for values in data.data_vars.values():
        if "time" not in values.dims:
            continue
        finite = np.isfinite(values).all(dim="time")
        complete = finite if complete is None else complete & finite
    if complete is None:
        return data
    return data.where(complete)