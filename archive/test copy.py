"""Build an absolute-temperature time series from Berkeley Earth TAVG files.

Each file stores a temperature anomaly. Adding that file's own climatology,
indexed by day_of_year, gives temperature in degrees C. day_of_year already
matches the 365-day climatology, including leap years.
"""

from pathlib import Path

import numpy as np
import xarray as xr

DATA_DIR = Path("/Volumes/DataCenter/Reanalysis_data/BerkeleyEarth")
YEARS = list(range(1960, 2021, 10))


def read_absolute_tavg(path):
    print ('Reading file: ', path)
    """Return absolute TAVG for one decade file."""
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
    tavg = ds["temperature"] + climatology
    tavg.name = "tavg"
    tavg.attrs = {
        "units": "degree C",
        "long_name": "Air surface temperature",
        "note": "Anomaly plus the 1951-1980 climatology from the same file",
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
    out = xr.Dataset(
        {"tavg": tavg},
        coords={
            "time": ("time", time),
            "latitude": ds["latitude"],
            "longitude": ds["longitude"],
        },
    )
    # Keep the decade in memory so it remains usable after the file is closed.
    out.load()
    ds.close()
    return out

files = [DATA_DIR / f"Complete_TAVG_Daily_LatLong1_{year}.nc" for year in YEARS] 
decades = [read_absolute_tavg(path) for path in files]
tavg = xr.concat(decades, dim="time").sortby("time")

complete_years = []
for year in np.unique(tavg.time.dt.year.values):
    this_year = tavg.time.values[tavg.time.dt.year.values == year]
    year_start = np.datetime64(f"{int(year):04d}-01-01")
    year_end = np.datetime64(f"{int(year):04d}-12-31")
    if this_year.min() == year_start and this_year.max() == year_end:
        complete_years.append(int(year))
tavg = tavg.sel(time=tavg.time.dt.year.isin(complete_years))

print(f"start: {np.datetime_as_string(tavg.time.values[0], unit='D')}")
print(f"end: {np.datetime_as_string(tavg.time.values[-1], unit='D')}")
print(f"n_years: {len(complete_years)}")
print(f"n_months: {len(np.unique(tavg.time.dt.strftime('%Y-%m').values))}")
print(f"n_days: {tavg.sizes['time']}")
print(
    "latitude: "
    f"{float(tavg.latitude.min())} to {float(tavg.latitude.max())}, "
    f"n={tavg.sizes['latitude']}"
)
print(
    "longitude: "
    f"{float(tavg.longitude.min())} to {float(tavg.longitude.max())}, "
    f"n={tavg.sizes['longitude']}"
)
