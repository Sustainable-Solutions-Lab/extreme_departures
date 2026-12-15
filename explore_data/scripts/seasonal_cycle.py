r"""

* Remove the seasonal cycle from daily temperature *

For each grid cell, remove the seasonal cycle from the daily temperature series while retaining the slowly 
varying temperature level. We will estimate the long-term trend in a later step and use the resulting daily 
departures to assess whether warm spells are becoming more extreme or persistent.

We considered four methods. Use Method 4 for the current analysis. 


** Method 1. Fixed reference period **

Estimate one typical temperature for each calendar date using a fixed reference period, such as 1980-2010 
inclusive. Apply the same seasonal cycle to every year. For example, use the same July 15 estimate throughout the record.

A fixed seasonal cycle can leave changes in the seasonal mean in the adjusted data. If summers warm faster than the 
annual average, summer departures may become more positive even if daily variability around the evolving summer mean 
stays the same. This makes the method less suitable for our analysis.


** Method 2. Centered 31-year window with circular smoothing ** 

Estimate a separate seasonal cycle for each target year \(j\). First average temperatures for each calendar date over 
the 2N+1 years from \(j-N\) through \(j+N\). Then smooth the resulting 365-day climatology with a centered 31-day moving 
average that wraps around the ends of the calendar-year table.

For example, for January 1, 1980, calculate the calendar-date averages over 1965-1995 for N = 15. Then average the 15 values for 
December 17-31 and the 16 values for January 1-16. All 31 values come from the same climatology computed over 1965-1995.

The baseline can jump at New Year because December 31 and January 1 use separately estimated climatologies.


** Method 3. Centered 31-year window with chronological smoothing ** 

For each target date \(t\) in year \(j\), use the following procedure at each grid cell.

1. Identify the reference dates. Find the same month and day as \(t\) in each year from \(j-N\) through \(j+N\), inclusive.

2. Build the climatological profile. Extract 365 consecutive daily temperatures around each reference date, from 182 days before 
through 182 days after. Follow the actual sequence of dates across New Year. Average the 31 windows by day offset to produce one 
365-day climatological profile. For example, average all values at offset \(-1\) together, all values at offset \(0\) together, 
and so on.

3. Calculate two averages from the same profile:
 - \(C_{31}(t)\) is the climatological daily temperature, calculated over the central 31 days, from offset \(-N\) through \(+N\).
 - \(L_{365}(t)\) is the local climatological temperature level, calculated over all 365 days, from offset \(-182\) through \(+182\).

4. Subtract the seasonal departure. Calculate the seasonal departure as \(S(t)=C_{31}(t)-L_{365}(t)\). The seasonally adjusted 
daily temperature is: 

\[
T_{\mathrm{adj}}(t)
=T_{\mathrm{raw}}(t)-S(t)
=T_{\mathrm{raw}}(t)-C_{31}(t)+L_{365}(t).
\]

For example, for January 1, 1980, the reference dates are January 1 of 1965-1995 for N = 15. The central 31-day portion of the window around 
January 1, 1965 includes December 17-31, 1964 and January 1-16, 1965. Across all 31 reference windows, the December observations come 
from 1964-1994 and the January observations come from 1965-1995. As the target moves from December 31 to January 1, the reference 
dates advance by one day as well. This avoids the artificial jump from switching between yearly climatologies, which could affect 
the measured duration of warm spells that cross New Year.

Adding back \(L_{365}(t)\) retains the slowly varying temperature level for the later trend fit. Because this level is calculated over 
a moving window, the adjustment can change individual calendar-year means.


** Method 4. Smooth seasonal cycle that changes over time ** 

Use this method to remove the seasonal cycle at each grid cell while retaining all 44 years of daily data from 1979 through 2022. Fit 
one model per grid cell using the full record. The model estimates how much warmer or cooler each calendar date typically is relative 
to its year's average and allows that difference to change over time.

1. Temporarily subtract each calendar year's mean. 

At each grid cell, calculate the average daily temperature for each calendar year. Subtract that same value from every daily temperature 
in that year to create the data for the seasonal fit.

For example, if the annual mean in 2022 was 12°C, subtract 12°C from every daily temperature in 2022. A July 15 observation of 22°C 
then enters the seasonal fit as \(+10\)°C. Keep the original daily temperatures for Step 4.

2. Set up a smooth seasonal curve

Match dates by month and day on a common 365-day calendar, so March 1 has the same seasonal position in every year. Start with three 
sine-cosine pairs, with periods of one year, half a year, and one-third of a year. Together, these terms describe a smooth seasonal 
cycle that wraps around New Year. 

3. Let the seasonal curve evolve and fit it across all years

Include each of the six seasonal terms and its interaction with year minus the midpoint of the record. The first six terms describe the 
seasonal cycle near the middle of the record. The six interactions describe how it changes over time.

4. Subtract the fitted seasonal correction from the original daily temperatures


------------------------------

- Leap days. There should have no leap days in the input data. 

- Incomplete final year. The last year may stop before 31 December (ERA5 2026, Berkeley 2022). Its mean would 
  miss part of the seasonal cycle, so the curve is fitted on complete 365-day years only and then subtracted 
  from every day, including the incomplete year.

- Land cells. The input is the (time, cell) land series. Cells are fitted in blocks. Only the 12 coefficients 
  per cell are saved; the seasonally adjusted series is rebuilt from them when needed.

"""

from pathlib import Path

import numpy as np
import xarray as xr

from scripts.weighted_mean import check_land_cells

N_HARMONICS = 3
DAYS_PER_YEAR = 365
CHUNK_CELLS = 4000
MONTH_START = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
OUTPUT_DIR = Path(
    "/Users/duanlei/Desktop/File/Research/Github_local/DataCenter"
    "/extreme_departures/output"
)


def _day_of_year_index(time):
    """Return a 0..364 index from month and day, with the same index every year."""
    month = np.asarray(time.dt.month.values, dtype=int)
    day = np.asarray(time.dt.day.values, dtype=int)
    if np.any((month == 2) & (day == 29)):
        raise ValueError("Input contains 29 February; seasonal_cycle expects no leap days.")
    day_index = MONTH_START[month - 1] + day - 1
    if np.any((day_index < 0) | (day_index >= DAYS_PER_YEAR)):
        raise ValueError("Day index is outside 0..364.")
    return day_index


def _complete_years(time):
    """Return the years with 365 days. Only the last year may be shorter.

    A shorter last year must start on 1 January.
    """
    day_index = _day_of_year_index(time)
    years = np.asarray(time.dt.year.values, dtype=int)
    unique = np.unique(years)
    complete = []
    for year in unique:
        n_days = int(np.count_nonzero(years == year))
        if n_days == DAYS_PER_YEAR:
            complete.append(int(year))
        elif year != unique[-1]:
            raise ValueError(f"Year {year} does not have {DAYS_PER_YEAR} days.")
        elif day_index[years == year][0] != 0:
            raise ValueError(f"The incomplete last year {year} does not start on 1 January.")
    if not complete:
        raise ValueError("No complete year is available for the seasonal fit.")
    return np.array(complete, dtype=int)


def _seasonal_design(time, n_harmonics, year_mid):
    """Build the harmonic design: seasonal terms, then the same terms times (year - midpoint)."""
    day_index = _day_of_year_index(time)
    tau = np.asarray(time.dt.year.values, dtype=float) - year_mid
    columns = []
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * k * day_index / DAYS_PER_YEAR
        columns.append(np.cos(angle))
        columns.append(np.sin(angle))
    n_seasonal = len(columns)
    for i in range(n_seasonal):
        columns.append(columns[i] * tau)
    return np.column_stack(columns).astype(np.float64, copy=False)


def fit_seasonal_coefficients(tavg, n_harmonics=N_HARMONICS):
    """Fit the time-varying seasonal curve at every cell, one block of cells at a time.

    The fit uses complete years only. Each of those years has its mean removed
    first. Returns the coefficients on (term, cell), the year midpoint, and the
    fitted years. A cell with a missing value in the fitted years stays missing.
    """
    if int(n_harmonics) != n_harmonics or n_harmonics < 1:
        raise ValueError("n_harmonics must be a positive integer.")
    n_harmonics = int(n_harmonics)
    ordered = tavg.transpose("time", "cell")
    fitted_years = _complete_years(ordered.time)
    year_mid = 0.5 * (float(fitted_years.min()) + float(fitted_years.max()))
    years = np.asarray(ordered.time.dt.year.values, dtype=int)
    fit_rows = np.isin(years, fitted_years)
    design = _seasonal_design(ordered.time, n_harmonics, year_mid)[fit_rows]
    solver = np.linalg.pinv(design)
    year_masks = [years[fit_rows] == year for year in fitted_years]

    n_cell = int(ordered.sizes["cell"])
    coefficients = np.full((design.shape[1], n_cell), np.nan, dtype=np.float64)
    for start in range(0, n_cell, CHUNK_CELLS):
        stop = min(start + CHUNK_CELLS, n_cell)
        print(f"Seasonal fit cells {start}-{stop} of {n_cell}")
        raw = np.asarray(ordered.isel(cell=slice(start, stop)).values)[fit_rows]
        complete = np.isfinite(raw).all(axis=0)
        if not complete.any():
            continue
        demeaned = raw[:, complete].astype(np.float64)
        for mask in year_masks:
            demeaned[mask] -= demeaned[mask].mean(axis=0)
        coefficients[:, start:stop][:, complete] = solver @ demeaned
    result = xr.DataArray(
        coefficients,
        dims=("term", "cell"),
        coords={
            "term": np.arange(design.shape[1]),
            "latitude": ("cell", np.asarray(ordered.latitude.values)),
            "longitude": ("cell", np.asarray(ordered.longitude.values)),
        },
        name="coefficient",
    )
    return result, year_mid, fitted_years


def adjusted_series(tavg, coefficients, n_harmonics, year_mid):
    """Return temperature minus the fitted seasonal curve, without loading it.

    The result is split into blocks of cells, so only the cells that are used
    are read.
    """
    ordered = tavg.transpose("time", "cell")
    design = xr.DataArray(
        _seasonal_design(ordered.time, n_harmonics, year_mid),
        dims=("time", "term"),
        coords={"time": ordered.time},
    )
    beta = coefficients.reset_coords(drop=True).chunk({"cell": CHUNK_CELLS})
    correction = xr.dot(design, beta, dim="term")
    temperature = ordered.chunk({"time": -1, "cell": CHUNK_CELLS})
    series = (temperature - correction).astype(np.float32)
    series = series.transpose("time", "cell")
    series.name = "tavg_seasonal_departures"
    series.attrs = {
        "units": "K",
        "long_name": "Temperature with the seasonal cycle removed",
        "seasonal_method": "Method 4",
        "seasonal_n_harmonics": int(n_harmonics),
        "seasonal_year_midpoint": float(year_mid),
        "latitude_axis": np.asarray(tavg.attrs["latitude_axis"]),
        "longitude_axis": np.asarray(tavg.attrs["longitude_axis"]),
    }
    return series


def _coefficients_path(data_source):
    """Return the saved seasonal-coefficients file."""
    return OUTPUT_DIR / f"{data_source}_two_step_seasonal_coefficients.nc"


def _save_coefficients(path, coefficients, n_harmonics, year_mid, fitted_years):
    """Write the coefficients, replacing the file only at the end."""
    dataset = coefficients.to_dataset()
    dataset["fitted_year"] = ("fitted_year", fitted_years)
    dataset.attrs = {
        "seasonal_method": "Method 4",
        "seasonal_n_harmonics": int(n_harmonics),
        "seasonal_year_midpoint": float(year_mid),
        "terms": "cos and sin of k = 1..n day-of-year harmonics, then each times (year - midpoint)",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    print("Saving file:", path)
    dataset.to_netcdf(temporary)
    temporary.replace(path)


def seasonal_cycle(data_source, tavg, n_harmonics=N_HARMONICS):
    """Remove a time-varying harmonic seasonal cycle and keep each year's mean.

    ``tavg`` is the (time, cell) land series. The fit uses ``n_harmonics``
    sine-cosine pairs and the same terms multiplied by year minus the midpoint
    of the complete years. It is estimated from year-demeaned temperatures in
    complete years and subtracted from every original value.

    The coefficients are read from or written to
    ``output/{data_source}_two_step_seasonal_coefficients.nc``. The returned
    seasonally adjusted series is built from them lazily and is not saved.
    """
    if not data_source:
        raise ValueError("seasonal_cycle needs a data_source.")
    check_land_cells(tavg, "seasonal_cycle")
    path = _coefficients_path(data_source)
    if not path.exists():
        coefficients, year_mid, fitted_years = fit_seasonal_coefficients(tavg, n_harmonics)
        _save_coefficients(path, coefficients, n_harmonics, year_mid, fitted_years)

    print("Reading saved file:", path)
    with xr.open_dataset(path) as dataset:
        coefficients = dataset["coefficient"].load()
        n_harmonics = int(dataset.attrs["seasonal_n_harmonics"])
        year_mid = float(dataset.attrs["seasonal_year_midpoint"])
    if coefficients.sizes["cell"] != tavg.sizes["cell"] or not np.allclose(
        coefficients.latitude.values, tavg.latitude.values
    ):
        raise ValueError(f"Saved coefficients do not match the land cells: {path}")
    return adjusted_series(tavg, coefficients, n_harmonics, year_mid)
