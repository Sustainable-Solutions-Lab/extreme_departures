from plot.plot_functions import plot_available_cells
from plot.plot_functions import plot_sample_cells_departures
from plot.plot_functions import plot_sample_cells_seasonal_anomaly
from plot.plot_functions import plot_departure_checks
from plot.plot_functions import plot_period_means
from plot.plot_functions import plot_global_temperature
from plot.plot_functions import open_figure_book, close_figure_book
from scripts.berkeley_tavg import load_berkeley_tavg
from scripts.dataset_summary import filter_data, summarize_dataset
from scripts.seasonal_cycle import seasonal_cycle
from scripts.long_term_trend import long_term_trend, load_long_term_trend
from scripts.one_step_detrending import one_step_detrending, load_one_step_baseline 
from scripts.extreme_metrics import extreme_metrics
from scripts.warming_trend import get_warming_trend
from scripts.metric_trends import get_warming_trend_relationship


data_source = 'berkeley_tavg' 
data_resolution = 'daily'   # 'daily' or 'hourly'
departure_source = 'two_step'  # 'one_step' or 'two_step' 
detrending_scale = 49 
metric_list = [
    'daily', 
    'yearly_1st',
    'yearly_2nd',
    'yearly_3rd',
    'DJF_1st',
    'DJF_2nd',
    'DJF_3rd',
    'MAM_1st',
    'MAM_2nd',
    'MAM_3rd',
    'JJA_1st',
    'JJA_2nd',
    'JJA_3rd',
    'SON_1st',
    'SON_2nd',
    'SON_3rd'
    ] 

def main():

    ################################################
    #### get data and filter data
    ################################################

    if data_source == 'berkeley_tavg':
        tavg = load_berkeley_tavg()
        summarize_dataset(tavg)
    else:
        raise ValueError(f"Invalid data source: {data_source}") 

    #### keep only grid cells that have all years available, no missing values, none values, etc. 
    tavg_filtered = filter_data(tavg)
    
    #### count number of grid cells
    n_cells = int(tavg_filtered.isel(time=0).notnull().sum()) 
    print(f"n_cells: {n_cells}")
    open_figure_book(
        departure_source,
        data_source=data_source,
        data_resolution=data_resolution,
        detrending_scale=detrending_scale,
        metric_list=metric_list,
    ) 
    plot_available_cells(tavg_filtered) 


    ################################################
    #### get warming trend
    ################################################

    warming_trend = get_warming_trend(tavg) 


    ################################################
    #### get temperature departures 
    ################################################

    if departure_source == 'one_step': 

        series = tavg_filtered
        departures = one_step_detrending(data_source, tavg_filtered, detrending_scale) 
        baseline = load_one_step_baseline(data_source, detrending_scale)
        series_label = "raw temperature"
        baseline_label = "weighted mean"

    elif departure_source == 'two_step':

        #### first, remove seasonal cycle (without removing annual average) 
        series = seasonal_cycle(data_source, tavg_filtered)
        plot_sample_cells_departures(tavg_filtered, series)
        plot_sample_cells_seasonal_anomaly(tavg_filtered, series)

        #### second, estimate and remove long-term trend
        departures = long_term_trend(data_source, series, detrending_scale)
        baseline = load_long_term_trend(data_source, detrending_scale)
        series_label = "seasonally adjusted"
        baseline_label = "weighted mean"

    else:
        raise ValueError(f"Invalid departure source: {departure_source}")

    plot_departure_checks(tavg_filtered, series, baseline, departures, series_label, baseline_label)


    ################################################
    #### examine trends of the departures 
    ################################################ 

    for metric_i in metric_list:

        #### get metric results
        metrics = extreme_metrics(
            departures,
            data_source=data_source,
            departure_source=departure_source,
            detrending_scale=detrending_scale,
            metric_name=metric_i,
        )
        plot_period_means(metrics)

        #### examine the relationship to warming 
        get_warming_trend_relationship(metrics, warming_trend)


    plot_global_temperature(warming_trend)

    close_figure_book() 
    


if __name__ == "__main__":
    main()
