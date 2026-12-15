"""Load absolute Berkeley Earth TAVG and its land fraction."""

from pathlib import Path

import numpy as np
import xarray as xr

DATA_DIR = Path("/Volumes/DataCenter/Reanalysis_data/BerkeleyEarth")
YEARS = list(range(1960, 2021, 10))


def read_absolute_tavg(path):
    """Return absolute TAVG for one decade file, without 29 February."""
    print("Reading file:", path)
    ds = xr.open_dataset(path)
    # Climatology is a non-leap year: position 58 is 28 February, 59 is 1 March.
    # 29 February uses the 28 February map.
    month_start = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
    month = ds["month"].astype(int)
    day = ds["day"].astype(int)
    day = xr.where((month == 2) & (day == 29), 28, day)
    day_index = xr.DataArray(
        month_start[month.values - 1] + day.values - 1,
        dims="time",
    )
    climatology = ds["climatology"].isel(day_number=day_index)
    tavg = (ds["temperature"] + climatology + np.float32(273.15)).astype(np.float32)
    tavg.name = "tavg"
    tavg.attrs = {
        "units": "K",
        "long_name": "Air surface temperature",
        "note": "Anomaly plus the 1951-1980 climatology from the same file, converted to kelvin",
    }
    leap_day = (month == 2) & (ds["day"].astype(int) == 29)
    tavg = tavg.isel(time=~leap_day)

    kept = ~leap_day
    time = [
        np.datetime64(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
        for year, month, day in zip(
            ds["year"].values[kept.values],
            ds["month"].values[kept.values],
            ds["day"].values[kept.values],
        )
    ]
    tavg = tavg.assign_coords(
        time=("time", time),
        latitude=ds["latitude"],
        longitude=ds["longitude"],
    )
    # Keep the decade in memory so it remains usable after the file is closed.
    tavg.load()
    ds.close()
    return tavg


def _keep_complete_years(tavg):
    """Keep full years, and the last year when it starts on 1 January.

    A year before the last one must run from 1 January through 31 December.
    The last year is kept through its final available day, so an incomplete
    year such as 2022 stays in the record.
    """
    years = np.unique(tavg.time.dt.year.values)
    last_year = int(years.max())
    kept_years = []
    for year in years:
        this_year = tavg.time.values[tavg.time.dt.year.values == year]
        year_start = np.datetime64(f"{int(year):04d}-01-01")
        year_end = np.datetime64(f"{int(year):04d}-12-31")
        starts = this_year.min() == year_start
        ends = this_year.max() == year_end
        if starts and (ends or int(year) == last_year):
            kept_years.append(int(year))
    return tavg.sel(time=tavg.time.dt.year.isin(kept_years))


def _read_land_fraction(path):
    """Return the land fraction on the temperature grid. Ocean is 0."""
    ds = xr.open_dataset(path)
    land_fraction = ds["land_mask"].load()
    land_fraction.name = "land_fraction"
    ds.close()
    return land_fraction


def load_berkeley_tavg():
    """Return absolute temperature and the land fraction.

    Temperature is the full latitude-longitude series, built in memory from
    the decade files. The land fraction comes from the first decade file.
    """
    land_fraction = _read_land_fraction(
        DATA_DIR / f"Complete_TAVG_Daily_LatLong1_{YEARS[0]}.nc"
    )
    files = [DATA_DIR / f"Complete_TAVG_Daily_LatLong1_{year}.nc" for year in YEARS]
    decades = [read_absolute_tavg(path) for path in files]
    tavg = xr.concat(decades, dim="time").sortby("time")
    tavg = _keep_complete_years(tavg)
    return tavg, land_fraction
