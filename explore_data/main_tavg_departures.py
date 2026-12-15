from pathlib import Path

import numpy as np

from plot.plot_functions import plot_available_cells
from plot.plot_functions import plot_departure_checks
from plot.plot_functions import plot_period_means
from plot.plot_functions import plot_trend_comparison, plot_warming_trend_relationship
from plot.plot_functions import open_figure_book, close_figure_book
from inputs.berkeley_tavg import load_berkeley_tavg
from inputs.era5_tavg import load_era5_tavg
from scripts.dataset_summary import open_land_dataset, save_land_cells
from scripts.dataset_summary import summarize_dataset
from scripts.seasonal_cycle import seasonal_cycle
from scripts.long_term_trend import long_term_trend, load_long_term_trend
from scripts.one_step_detrending import one_step_detrending, load_one_step_baseline 
from scripts.extreme_metrics import extreme_metrics, VARIANT_COUNTERPART
from scripts.spell_metrics import spell_metrics, SPELL_METRICS, SPELL_METRIC_COUNTERPART, SAME_SPELL_PARTNER
from scripts.metric_trends import compare_trends
from scripts.metric_trends import get_annual_trend_relationship, get_warming_trend_relationship
from scripts.warming_trend import annual_mean, centered_annual_mean


data_source = 'era5_tavg' 
departure_source = 'one_step'  # 'one_step' or 'two_step' 
data_resolution = 'daily'   # 'daily' or 'hourly' 
detrending_scale = 49 
 
metric_list_main       = ['warm_sign', 'warm_dd', 'warm_day'] #, 'cold_sign', 'cold_dd', 'cold_day'] #, 'warm_excess'] 
metric_list_secondary  = ['sigma_T', 'sigma_I', 'tau'] 
metric_list_simplified = ['warm_spell_len', 'warm_spell_dd', 'warm_day_mean'] #,'cold_spell_len', 'cold_spell_dd', 'cold_day_mean']
metric_list_flat       = ['warm_sign_flat', 'warm_dd_flat'] #, 'cold_sign_flat', 'cold_dd_flat']
metric_list_whole_run  = ['warm_run_len', 'warm_run_dd'] #, 'cold_run_len', 'cold_run_dd']
metric_list_same_spell = ['warm_spell_len_daywt', 'warm_spell_dd_daywt'] #, 'cold_spell_len_daywt', 'cold_spell_dd_daywt']
metric_list_spread     = ['warm_spell_len_sd', 'warm_spell_len_vm'] #, 'cold_spell_len_sd', 'cold_spell_len_vm']
metric_list = (
    metric_list_main + metric_list_flat + metric_list_whole_run + metric_list_simplified
    + metric_list_same_spell + metric_list_spread
)

# each metric that is compared with a main metric, and the group it is listed under
MAIN_COUNTERPART = {**VARIANT_COUNTERPART, **SPELL_METRIC_COUNTERPART}
METRIC_GROUPS = (
    ("2 flat (weights off)", metric_list_flat),
    ("3 whole run (window off)", metric_list_whole_run),
    ("4 simplified (per spell)", metric_list_simplified),
    ("5 per day vs per spell, same spells", metric_list_same_spell),
)

test_mode = True 
test_box_degrees = 2.5

INPUT_DIR = Path("/Users/duanlei/Desktop/File/Research/Github_local/DataCenter/extreme_departures/input")
LAND_FILES = {
    "berkeley_tavg": INPUT_DIR / "berkeley_tavg_land.nc",
    "era5_tavg": INPUT_DIR / "era5_tavg_land.nc",
}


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


def regress_extreme_metric(departures, metric_name, g_series, settings, annual=False):
    """Regress one daily metric of ``extreme_metrics`` on G, daily or (annual=True) on its yearly means."""
    metrics = extreme_metrics(departures, metric_name=metric_name, **settings)
    regress = get_annual_trend_relationship if annual else get_warming_trend_relationship
    return regress(metrics, g_series, **settings)


def regress_spell_metric(departures, metric_name, gmt_annualMean, settings):
    """Annual regression of one yearly spell metric on the calendar-year mean of G."""
    yearly = spell_metrics(departures, metric_name=metric_name, **settings)
    return get_annual_trend_relationship(yearly, gmt_annualMean, **settings)


def examine_variant_metric(departures, metric_name, gmt_365centered, gmt_annualMean, box_degrees):
    """Regress one in-between, simplified, same-spell or spread metric on G and compare it.

    - In-between metrics (``*_flat``, ``*_run_*``) are daily: daily regression, compared
      with the main daily regression.
    - Simplified spell metrics are yearly: annual regression, compared with the main
      daily regression.
    - Day-weighted spell metrics (``*_daywt``) are yearly and use the same spells and year
      rule as the simplified ones: annual regression, compared with the same spells counted
      once each, and with the annual regression of the main metric.
    - Spread metrics (``*_sd``, ``*_vm``) get only the annual regression.
    The sizes differ, so comparisons are in % per K.
    Returns the trends and a list of (description, comparison numbers from ``compare_trends``).
    """
    settings = dict(
        data_source=data_source,
        departure_source=departure_source,
        detrending_scale=detrending_scale,
        test_box_degrees=box_degrees,
    )
    rows = []
    if metric_name in SPELL_METRICS:
        trends = regress_spell_metric(departures, metric_name, gmt_annualMean, settings)
        label = f"{metric_name}, annual"
    else:
        trends = regress_extreme_metric(departures, metric_name, gmt_365centered, settings)
        label = f"{metric_name}, daily"
    plot_warming_trend_relationship(trends, box_degrees=box_degrees)

    if metric_name in SAME_SPELL_PARTNER:
        partner, main_name = SAME_SPELL_PARTNER[metric_name]
        partner_trends = regress_spell_metric(departures, partner, gmt_annualMean, settings)
        plot_trend_comparison(trends, partner_trends, label, f"{partner}, annual", field="rel_slope")
        rows.append((f"vs {partner}, annual", compare_trends(trends, partner_trends, "rel_slope")))
        main_annual = regress_extreme_metric(departures, main_name, gmt_annualMean, settings, annual=True)
        rows.append((f"vs {main_name}, annual", compare_trends(main_annual, trends, "rel_slope")))
    elif metric_name in MAIN_COUNTERPART:
        main_name = MAIN_COUNTERPART[metric_name]
        main_trends = regress_extreme_metric(departures, main_name, gmt_365centered, settings)
        plot_trend_comparison(main_trends, trends, f"{main_name}, daily", label, field="rel_slope")
        rows.append((f"vs {main_name}, daily", compare_trends(main_trends, trends, "rel_slope")))
    return trends, rows


def print_summary(rows):
    """Print one line per comparison: the group, the pattern correlation of the slopes in % per K, and the area shares with p <= 0.05."""
    print()
    print(f"{'group':<38}{'metric':<24}{'compared with':<28}{'corr':>6}{'both':>8}{'first':>8}{'second':>8}{'neither':>9}")
    for group, name, other, comparison in rows:
        shares = comparison["shares"]
        print(
            f"{group:<38}{name:<24}{other:<28}{comparison['correlation']:>6.2f}{shares['both']:>8.1%}"
            f"{shares['first_only']:>8.1%}{shares['second_only']:>8.1%}{shares['neither']:>9.1%}"
        )


def print_spread_check(trend_store):
    """Check that the gap between the day-weighted and the per-spell length slopes is the slope of variance / mean.

    sum(L^2) / sum(L) = mean(L) + variance(L) / mean(L), and a slope is linear in the
    yearly values, so the two should agree exactly (correlation and ratio 1.00).
    """
    names = ("warm_spell_len_daywt", "warm_spell_len", "warm_spell_len_vm")
    if not all(name in trend_store for name in names):
        return
    daywt, per_spell, spread = (trend_store[name] for name in names)
    gap = daywt.copy()
    gap["slope"] = daywt["slope"] - per_spell["slope"]
    check = compare_trends(spread, gap)
    print()
    print("Slope of (day-weighted - per-spell length) against slope of variance / mean:")
    print(f"  correlation {check['correlation']:.2f}, ratio {check['ratio']:.2f} (both should be 1.00)")


def main():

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

    if data_source == 'era5_tavg':
        gmt_365centered = centered_annual_mean(gmt)
        gmt_annualMean = annual_mean(gmt)

    summarize_dataset(tavg)


    ### open figure book
    open_figure_book(
        departure_source,
        data_source=data_source,
        data_resolution=data_resolution,
        detrending_scale=detrending_scale,
        metric_list=metric_list,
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

    if test_mode: 

        #### if true, keep one land cell in each box
        departures = subset_spread_cells(departures, test_box_degrees)


    summary = []  # one row per comparison, printed at the end
    trend_store = {}  # annual regressions of the spell metrics, for the spread check

    for metric_i in metric_list:

        #### in-between and simplified metrics: compared with the main daily regression
        if metric_i in MAIN_COUNTERPART or metric_i in SPELL_METRICS:
            if data_source != 'era5_tavg':
                raise ValueError("The in-between and spell metrics are only set up for era5_tavg.")
            trend_store[metric_i], comparisons = examine_variant_metric(
                departures,
                metric_i,
                gmt_365centered,
                gmt_annualMean,
                test_box_degrees if test_mode else None,
            )
            group = next((name for name, members in METRIC_GROUPS if metric_i in members), "6 spread of spell lengths")
            summary += [(group, metric_i, other, comparison) for other, comparison in comparisons]
            continue

        #### get metric results
        metrics = extreme_metrics(
            departures,
            data_source=data_source,
            departure_source=departure_source,
            detrending_scale=detrending_scale,
            metric_name=metric_i,
            test_box_degrees=test_box_degrees if test_mode else None,
        )
        #### plot the mean of these metrics over the last N years for each grid cell in a map
        plot_period_means(metrics, box_degrees=test_box_degrees if test_mode else None)

        #### examine the relationship to warming 
        ## 1. regression at daily scale
        if data_source == 'era5_tavg':
            trends = get_warming_trend_relationship(
                metrics,
                gmt_365centered,
                data_source=data_source,
                departure_source=departure_source,
                detrending_scale=detrending_scale,
                test_box_degrees=test_box_degrees if test_mode else None,
            )
            plot_warming_trend_relationship(
                trends, box_degrees=test_box_degrees if test_mode else None
            )

        ## 2. regression at annual scale, and its comparison with the daily one
        if data_source == 'era5_tavg':
            annual_trends = get_annual_trend_relationship(
                metrics,
                gmt_annualMean,
                data_source=data_source,
                departure_source=departure_source,
                detrending_scale=detrending_scale,
                test_box_degrees=test_box_degrees if test_mode else None,
            )
            plot_warming_trend_relationship(
                annual_trends, box_degrees=test_box_degrees if test_mode else None
            )
            plot_trend_comparison(trends, annual_trends, "daily", "annual")
            summary.append(("1 main (daily vs annual)", metric_i, "annual", compare_trends(trends, annual_trends, "rel_slope")))

    print_summary(summary)
    print_spread_check(trend_store)
    print ()
    print ('done here') 
    close_figure_book() 

    # plot_global_temperature(warming_trend)
    # close_figure_book() 

if __name__ == "__main__":
    main()
