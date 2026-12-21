from pathlib import Path

import numpy as np

from plot.plot_functions import plot_available_cells
from plot.plot_functions import plot_departure_checks
from plot.plot_functions import plot_period_means
from plot.plot_functions import plot_warming_trend_pages
from plot.plot_functions import open_figure_book, close_figure_book
from inputs.berkeley_tavg import load_berkeley_tavg
from inputs.era5_tavg import load_era5_tavg
from scripts.dataset_summary import open_land_dataset, save_land_cells
from scripts.dataset_summary import summarize_dataset
from scripts.seasonal_cycle import seasonal_cycle
from scripts.long_term_trend import long_term_trend, load_long_term_trend
from scripts.one_step_detrending import one_step_detrending, load_one_step_baseline 
from scripts.extreme_metrics import extreme_metrics, OUTPUT_DIR
from scripts.metric_trends import SEASONS, get_season_trend_relationship, get_warming_trend_relationship
from scripts.warming_trend import centered_annual_mean


data_source = 'era5_tavg' 
departure_source = 'one_step'  # 'one_step' or 'two_step' 
data_resolution = 'daily'   # 'daily' or 'hourly' 
detrending_scale = 49 
regression_weights = 'equal'  # 'none' or 'equal'
metric_list = [
    # 'ws_day',
    'ws_day', 'ws_degreeDay', 'ws_degree', 
    'cs_day', 'cs_degreeDay', 'cs_degree', 
    'ws_excess', 
    ]


test_mode = True 
test_one_in = 100  # keep 1 cell in every 16, 36, 64 or 100 cells (boxes of 4x4, 6x6, 8x8, 10x10 cells)
rm_previous_runs = False 
only_significant = True 


INPUT_DIR = Path("/Users/duanlei/Desktop/File/Research/Github_local/DataCenter/extreme_departures/input")
LAND_FILES = {
    "berkeley_tavg": INPUT_DIR / "berkeley_tavg_land.nc",
    "era5_tavg": INPUT_DIR / "era5_tavg_land.nc",
}


def remove_previous_runs():
    """Delete the saved metric and trend files, so that they are all calculated again.

    Only the NetCDF files in output/extreme_metrics and output/metric_trends are removed.
    Nothing else under output/ or input/ is touched.
    """
    for folder_name in ("extreme_metrics", "metric_trends"):
        for path in (OUTPUT_DIR / folder_name).glob("*.nc*"):  # also unfinished ".nc.partial" files
            path.unlink()
        print(f"Removed previous runs in output/{folder_name}")


def box_degrees_for(departures, one_in):
    """Return the box size in degrees that holds ``one_in`` grid cells (a square, e.g. 16 = 4x4 cells).

    The box has an even number of cells per side, so its center is a grid cell.
    """
    cells_per_side = int(round(np.sqrt(one_in)))
    if cells_per_side**2 != one_in or cells_per_side % 2:
        raise ValueError(f"test_one_in must be 16, 36, 64 or 100: {one_in}")
    spacing = abs(float(np.asarray(departures.attrs["latitude_axis"])[1] - departures.attrs["latitude_axis"][0]))
    return cells_per_side * spacing


def subset_spread_cells(departures, degrees):
    """Keep the land cell nearest the center of each ``degrees`` latitude-longitude box.

    Boxes start at multiples of ``degrees``, matching the boxes used for the map.
    Every box that has land keeps one cell, and ties keep the first cell.
    """
    if degrees <= 0:
        raise ValueError(f"degrees must be positive: {degrees}")
    cell_lat = np.asarray(departures.latitude.values, dtype=np.float64)
    cell_lon = np.asarray(departures.longitude.values, dtype=np.float64)
    lat_box = np.floor(cell_lat / degrees).astype(np.int64)
    lon_box = np.floor(cell_lon / degrees).astype(np.int64)
    distance = (cell_lat - (lat_box + 0.5) * degrees) ** 2 + (
        cell_lon - (lon_box + 0.5) * degrees
    ) ** 2
    order = np.lexsort((np.arange(cell_lat.size), distance, lon_box, lat_box))
    first = np.ones(order.size, dtype=bool)
    first[1:] = (lat_box[order][1:] != lat_box[order][:-1]) | (
        lon_box[order][1:] != lon_box[order][:-1]
    )
    chosen = np.sort(order[first])
    print(f"test_mode cells: {chosen.size} of {cell_lat.size}")
    return departures.isel(cell=chosen)


def main():

    if rm_previous_runs:
        remove_previous_runs()

    ################################################
    #### get data and filter data
    ################################################

    if data_source not in LAND_FILES:
        raise ValueError(f"Invalid data source: {data_source}")
    land_file = LAND_FILES[data_source]
    if land_file.exists(): 
        tavg, gmt = open_land_dataset(land_file)
    else:
        if data_source == 'berkeley_tavg':
            temperature, land_fraction = load_berkeley_tavg()
        elif data_source == 'era5_tavg':
            temperature, land_fraction = load_era5_tavg()
        else:
            raise ValueError(f"Invalid data source: {data_source}")

        save_land_cells(land_file, temperature, land_fraction)
        tavg, gmt = open_land_dataset(land_file)

    gmt_365centered = centered_annual_mean(gmt)

    summarize_dataset(tavg)


    ### open figure book
    open_figure_book(
        departure_source,
        data_source=data_source,
        data_resolution=data_resolution,
        detrending_scale=detrending_scale,
        metric_list=metric_list,
        regression_weights=regression_weights,
    ) 
    plot_available_cells(tavg) 


    ################################################
    #### get temperature departures 
    ################################################

    if departure_source == 'one_step': 

        series = tavg
        departures = one_step_detrending(data_source, series, detrending_scale) 
        baseline = load_one_step_baseline(data_source, detrending_scale, series)
        series_label = "raw temperature"
        baseline_label = "weighted mean"

    elif departure_source == 'two_step':

        #### first, remove seasonal cycle (without removing annual average) 
        series = seasonal_cycle(data_source, tavg)

        #### second, estimate and remove long-term trend
        departures = long_term_trend(data_source, series, detrending_scale)
        baseline = load_long_term_trend(data_source, detrending_scale, series)
        series_label = "seasonally adjusted"
        baseline_label = "weighted mean" 

    else:
        raise ValueError(f"Invalid departure source: {departure_source}")

    plot_departure_checks(tavg, series, baseline, departures, series_label, baseline_label)



    ################################################
    #### examine trends of the departures 
    ################################################ 

    box_degrees = None

    if test_mode:

        #### if true, keep one land cell in each box
        box_degrees = box_degrees_for(departures, test_one_in)
        departures = subset_spread_cells(departures, box_degrees)

    for metric_name in metric_list:

        #### get the metric (no window: whole runs of the departures)
        metrics = extreme_metrics(
            departures,
            data_source=data_source,
            departure_source=departure_source,
            detrending_scale=detrending_scale,
            metric_name=metric_name,
            test_box_degrees=box_degrees,
        )
        #### daily regressions on global warming, with the significance test:
        #### all days ("Annual"), and the days of each season
        trend_options = dict(
            data_source=data_source,
            departure_source=departure_source,
            detrending_scale=detrending_scale,
            test_box_degrees=box_degrees,
            regression_weights=regression_weights,
        )
        results = {
            "Annual": get_warming_trend_relationship(metrics, gmt_365centered, **trend_options)
        }
        for season in SEASONS:
            results[season] = get_season_trend_relationship(
                metrics, gmt_365centered, season, **trend_options
            )
        #### with equal spell weights, the map shows the spell mean from the regression
        spell_mean = results["Annual"]["mean"] if regression_weights == "equal" else None
        plot_period_means(metrics, box_degrees=box_degrees, cell_mean=spell_mean)
        plot_warming_trend_pages(results, box_degrees=box_degrees)
        if only_significant:  # a second page with only the significant cells
            plot_warming_trend_pages(results, box_degrees=box_degrees, only_significant=True)

    print('done here')
    close_figure_book()


if __name__ == "__main__":
    main()
