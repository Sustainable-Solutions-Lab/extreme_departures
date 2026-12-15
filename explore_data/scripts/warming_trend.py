"""Daily area-weighted global mean temperature."""

import numpy as np
import xarray as xr


def get_warming_trend(temperature):
    """Return the daily global mean temperature.

    Each day is the mean of the finite grid cells, weighted by the cosine of
    latitude. Missing cells are left out of the mean and its weight. A day
    with no finite cells is missing.
    """
    if not isinstance(temperature, xr.DataArray):
        raise TypeError("get_warming_trend expects an xarray.DataArray")
    for dim in ("time", "latitude", "longitude"):
        if dim not in temperature.dims:
            raise ValueError(f"DataArray is missing the {dim} dimension.")

    weights = np.cos(np.deg2rad(temperature.latitude))
    mean = temperature.weighted(weights).mean(
        dim=("latitude", "longitude"), skipna=True
    )
    mean.name = "global_mean_temperature"
    mean.attrs["units"] = "K"
    mean.attrs["long_name"] = "Area-weighted global mean temperature"
    return mean


def annual_mean(global_mean):
    """Return the mean of each calendar year of the daily global temperature.

    Every year is expected to have 365 days (29 February is removed). A year
    without 365 finite days is missing, so a partial year never enters.
    """
    if "time" not in global_mean.dims:
        raise ValueError("global_mean is missing the time dimension.")
    by_year = global_mean.groupby("time.year")
    complete = by_year.count() == 365
    result = by_year.mean().where(complete)
    result.name = "annual_global_mean"
    result.attrs["units"] = "K"
    result.attrs["long_name"] = "Calendar-year global mean temperature"
    return result


def centered_annual_mean(global_mean):
    """Return a centered 365-day mean of the daily global temperature.

    The value on a day is the mean of the 182 days before it, that day, and
    the 182 days after it. The first and last 182 days have no full year
    around them, so they stay missing. A window that contains a missing day
    stays missing.
    """
    if "time" not in global_mean.dims:
        raise ValueError("global_mean is missing the time dimension.")
    values = np.asarray(global_mean.values, dtype=np.float64)
    n_time = values.size
    annual = np.full(n_time, np.nan, dtype=np.float64)
    half = 182
    window = 2 * half + 1
    if n_time >= window:
        finite = np.isfinite(values)
        filled = np.where(finite, values, 0.0)
        cumulative = np.cumsum(filled)
        count = np.cumsum(finite)
        centers = np.arange(half, n_time - half)
        stop = centers + half
        start = centers - half
        preceding = np.where(start == 0, 0.0, cumulative[start - 1])
        preceding_count = np.where(start == 0, 0, count[start - 1])
        total = cumulative[stop] - preceding
        present = count[stop] - preceding_count
        annual[centers] = np.where(present == window, total / window, np.nan)
    result = global_mean.copy(data=annual)
    result.name = "centered_annual_global_mean"
    result.attrs["units"] = "K"
    result.attrs["long_name"] = "Centered 365-day global mean temperature"
    result.attrs["window_days"] = window if n_time >= window else 365
    return result
