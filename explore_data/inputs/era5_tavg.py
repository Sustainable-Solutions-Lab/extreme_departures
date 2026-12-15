"""Load ERA5 daily-mean 2 m temperature and its land fraction."""

from pathlib import Path

import xarray as xr

DATA_DIR = Path("/Volumes/DataCenter/Reanalysis_data/ERA5/Daily")
LAND_MASK_PATH = Path(
    "/Users/duanlei/Desktop/File/Research/Github_local/DataCenter"
    "/extreme_departures/input/ERA5_Land_sea_mask.nc"
)


def _prepare_year(dataset):
    """Return one year of temperature in kelvin, without 29 February.

    Latitude and longitude stay in the source-file order. A short year, such
    as 2026, is kept.
    """
    tavg = dataset["t2m"]
    if "valid_time" in tavg.dims:
        tavg = tavg.rename({"valid_time": "time"})
    if "number" in tavg.coords:
        tavg = tavg.reset_coords("number", drop=True)

    leap_day = (tavg.time.dt.month == 2) & (tavg.time.dt.day == 29)
    tavg = tavg.isel(time=~leap_day.values)

    tavg.name = "tavg"
    tavg.attrs = {
        "units": "K",
        "long_name": "2 metre temperature",
        "note": "ERA5 daily mean in kelvin, without 29 February",
    }
    # Source files use a different time origin each year. Drop those encodings
    # so the years can be combined and written as one series.
    tavg.encoding = {"dtype": "float32"}
    for coordinate in ("time", "latitude", "longitude"):
        tavg[coordinate].encoding.clear()
    return tavg


def _open_years(files):
    """Open every year lazily, one file at a time, already on the common grid."""

    def preprocess(dataset):
        return _prepare_year(dataset).to_dataset()

    return xr.open_mfdataset(
        [str(path) for path in files],
        combine="by_coords",
        preprocess=preprocess,
        parallel=False,
        chunks={"valid_time": -1, "latitude": -1, "longitude": -1},
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )


def _read_land_fraction():
    """Return the ERA5 land fraction on the temperature grid. Ocean is 0."""
    print("Reading land mask:", LAND_MASK_PATH)
    dataset = xr.open_dataset(LAND_MASK_PATH)
    land_fraction = dataset["lsm"]
    if "valid_time" in land_fraction.dims:
        land_fraction = land_fraction.isel(valid_time=0, drop=True)
    if "number" in land_fraction.coords:
        land_fraction = land_fraction.reset_coords("number", drop=True)
    land_fraction = land_fraction.load()
    land_fraction.name = "land_fraction"
    dataset.close()
    return land_fraction


def load_era5_tavg():
    """Return lazy temperature and the land fraction.

    The yearly files stay on disk. This does not write the full latitude-longitude
    cube.
    """
    files = sorted(DATA_DIR.glob("era5_daily_mean_2m_temperature_*.nc"))
    if not files:
        raise FileNotFoundError(f"No ERA5 daily files in {DATA_DIR}")
    print(f"Reading {len(files)} files from {DATA_DIR}")
    tavg = _open_years(files)["tavg"].sortby("time")
    return tavg, _read_land_fraction()
