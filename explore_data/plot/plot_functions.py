"""Map plots for the filtered temperature series."""

from datetime import datetime
from pathlib import Path

import cartopy.crs as ccrs
import contourpy
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
from scripts.dataset_summary import land_cells_to_grid
from scripts.metric_trends import compare_trends
from scripts.seasonal_cycle import MONTH_START, _day_of_year_index
from scripts.warming_trend import centered_annual_mean

OUTPUT_DIR = Path(
    "/Users/duanlei/Desktop/File/Research/Github_local/DataCenter"
    "/extreme_departures/output"
)
CONTOUR_MAX_TICKS = 8  # colour-bar ticks, which are also the contour levels
SIGNIFICANT_CONTOUR_COLOR = "purple"
SIGNIFICANT_CONTOUR_WIDTH = 1.0
_figure_book = None
_figure_book_path = None
_figure_book_notes = None

_DEPARTURE_APPROACHES = {
    "one_step": (
        "A tricube-weighted moving mean was subtracted from raw temperature, "
        "with bandwidth (window + 1) / 2 and truncated ends."
    ),
    "two_step": (
        "The seasonal cycle was removed, and the same tricube-weighted "
        "moving mean was then subtracted, with bandwidth (window + 1) / 2 "
        "and truncated ends."
    ),
}


def _figure_book_record(
    created,
    pdf_path,
    data_source,
    data_resolution,
    departure_source,
    detrending_scale,
    metric_list,
):
    """Return the text that records how this figure book was made."""
    approach = _DEPARTURE_APPROACHES.get(departure_source, str(departure_source))
    metrics = "\n".join(f"- {name}" for name in metric_list)
    return (
        f"created: {created.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"pdf: {pdf_path.name}\n"
        "\n"
        f"data_source: {data_source}\n"
        f"data_resolution: {data_resolution}\n"
        f"departure_source: {departure_source}\n"
        f"approach: {approach}\n"
        f"detrending_scale: {detrending_scale}\n"
        "metrics:\n"
        f"{metrics}\n"
    )


def open_figure_book(
    departure_source,
    data_source,
    data_resolution,
    detrending_scale,
    metric_list,
):
    """Choose the figure book for this departure source before the first plot."""
    global _figure_book_path, _figure_book_notes
    if _figure_book is not None:
        raise RuntimeError("The figure book is already open.")
    created = datetime.now()
    stamp = created.strftime("%Y%m%d_%H%M%S")
    _figure_book_path = (
        OUTPUT_DIR / f"tavg_figures_{departure_source}_{stamp}.pdf"
    )
    _figure_book_notes = _figure_book_record(
        created,
        _figure_book_path,
        data_source,
        data_resolution,
        departure_source,
        detrending_scale,
        metric_list,
    )


def _open_figure_book():
    """Open the multi-page figure book on first use."""
    global _figure_book
    if _figure_book is None:
        if _figure_book_path is None:
            raise RuntimeError("Call open_figure_book before saving a figure.")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        _figure_book = PdfPages(_figure_book_path)
    return _figure_book


def _save_figure(fig, filename):
    """Append one figure to the PDF book.

    Map meshes are stored as bitmaps. Coastlines, axes, and text stay vectors.
    """
    for ax in fig.axes:
        for artist in ax.collections:
            name = type(artist).__name__
            if "Mesh" in name or "Quad" in name:
                artist.set_rasterized(True)
    _open_figure_book().savefig(fig, bbox_inches="tight", dpi=100)
    plt.close(fig)
    print("Added page:", filename)


def close_figure_book():
    """Finish the multi-page PDF and write the matching notes file."""
    global _figure_book, _figure_book_notes
    if _figure_book is None:
        return
    _figure_book.close()
    _figure_book = None
    notes_path = _figure_book_path.with_suffix(".txt")
    notes_path.write_text(_figure_book_notes, encoding="utf-8")
    _figure_book_notes = None
    print("Saved figure book:", _figure_book_path)
    print("Saved figure notes:", notes_path)


def _cell_time_mean(cells, block=365):
    """Return the mean over time of each land cell, reading one block of days at a time."""
    total = np.zeros(cells.sizes["cell"], dtype=np.float64)
    count = np.zeros(cells.sizes["cell"], dtype=np.int64)
    for start in range(0, cells.sizes["time"], block):
        values = np.asarray(
            cells.isel(time=slice(start, start + block)).transpose("time", "cell").values
        )
        finite = np.isfinite(values)
        total += np.where(finite, values, 0.0).sum(axis=0, dtype=np.float64)
        count += finite.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
    return xr.DataArray(
        mean,
        dims="cell",
        coords={"latitude": cells.latitude, "longitude": cells.longitude},
        name=cells.name,
        attrs=dict(cells.attrs),
    )


def plot_available_cells(tavg):
    """Map the mean of the last 20 years and save the figure.

    A (time, cell) land-cell list is averaged one block of days at a time and
    put back on the source grid, so ocean is blank.
    """
    end_year = int(tavg.time.dt.year.max())
    start_year = end_year - 19
    first = int(np.flatnonzero(tavg.time.dt.year.values >= start_year)[0])
    recent = tavg.isel(time=slice(first, None))
    if "cell" in tavg.dims:
        average = land_cells_to_grid(_cell_time_mean(recent))
    else:
        average = recent.mean(dim="time")
    values = np.ma.masked_invalid(average.values)

    fig = plt.figure(figsize=(10, 5))
    ax = plt.axes(projection=ccrs.EqualEarth())
    mesh = ax.pcolormesh(
        average.longitude,
        average.latitude,
        values,
        transform=ccrs.PlateCarree(),
        shading="auto",
    )
    ax.coastlines()
    plt.colorbar(mesh, ax=ax, label="K", shrink=0.7)
    ax.set_title(f"Available cells, mean temperature, {start_year}-{end_year}")
    _save_figure(fig, "tavg_last_20yr_mean.png")


def _choose_spread_cells(tavg_filtered, n_lat=4, n_lon=8, n_cells=32):
    """Pick available cells from latitude and longitude bands."""
    present = np.isfinite(tavg_filtered.isel(time=0).values)
    lat_idx, lon_idx = np.where(present)
    cell_lat = tavg_filtered.latitude.values[lat_idx]
    cell_lon = tavg_filtered.longitude.values[lon_idx]
    lat_edges = np.quantile(cell_lat, np.linspace(0, 1, n_lat + 1))
    lon_edges = np.quantile(cell_lon, np.linspace(0, 1, n_lon + 1))

    rng = np.random.default_rng(0)
    chosen = []
    used = set()
    for lat_band in range(n_lat):
        for lon_band in range(n_lon):
            lat_hi = lat_edges[lat_band + 1]
            lon_hi = lon_edges[lon_band + 1]
            if lat_band == n_lat - 1:
                in_lat = (cell_lat >= lat_edges[lat_band]) & (cell_lat <= lat_hi)
            else:
                in_lat = (cell_lat >= lat_edges[lat_band]) & (cell_lat < lat_hi)
            if lon_band == n_lon - 1:
                in_lon = (cell_lon >= lon_edges[lon_band]) & (cell_lon <= lon_hi)
            else:
                in_lon = (cell_lon >= lon_edges[lon_band]) & (cell_lon < lon_hi)
            candidates = np.flatnonzero(in_lat & in_lon)
            if len(candidates) == 0:
                continue
            pick = int(rng.choice(candidates))
            cell = (int(lat_idx[pick]), int(lon_idx[pick]))
            if cell not in used:
                chosen.append(cell)
                used.add(cell)

    if len(chosen) < n_cells:
        remaining = [
            (int(i), int(j))
            for i, j in zip(lat_idx, lon_idx)
            if (int(i), int(j)) not in used
        ]
        rng.shuffle(remaining)
        chosen.extend(remaining[: n_cells - len(chosen)])
    return chosen


def _choose_spread_land_cells(cells, n_lat=4, n_lon=4, n_cells=16):
    """Pick land cells from latitude and longitude bands; return cell positions."""
    cell_lat = np.asarray(cells.latitude.values)
    cell_lon = np.asarray(cells.longitude.values)
    lat_edges = np.quantile(cell_lat, np.linspace(0, 1, n_lat + 1))
    lon_edges = np.quantile(cell_lon, np.linspace(0, 1, n_lon + 1))

    rng = np.random.default_rng(0)
    chosen = []
    for lat_band in range(n_lat):
        if lat_band == n_lat - 1:
            in_lat = (cell_lat >= lat_edges[lat_band]) & (cell_lat <= lat_edges[lat_band + 1])
        else:
            in_lat = (cell_lat >= lat_edges[lat_band]) & (cell_lat < lat_edges[lat_band + 1])
        for lon_band in range(n_lon):
            if lon_band == n_lon - 1:
                in_lon = (cell_lon >= lon_edges[lon_band]) & (cell_lon <= lon_edges[lon_band + 1])
            else:
                in_lon = (cell_lon >= lon_edges[lon_band]) & (cell_lon < lon_edges[lon_band + 1])
            candidates = np.flatnonzero(in_lat & in_lon)
            if len(candidates) == 0:
                continue
            pick = int(rng.choice(candidates))
            if pick not in chosen:
                chosen.append(pick)

    if len(chosen) < n_cells:
        remaining = [i for i in range(cell_lat.size) if i not in set(chosen)]
        rng.shuffle(remaining)
        chosen.extend(remaining[: n_cells - len(chosen)])
    return chosen[:n_cells]


def _last_three_year_bounds(data):
    """Return the first and last year of the final three calendar years."""
    end_year = int(data.time.dt.year.max())
    return end_year - 2, end_year


def _select_years(data, start_year, end_year):
    """Keep the days from start_year through end_year."""
    return data.sel(
        time=(data.time.dt.year >= start_year)
        & (data.time.dt.year <= end_year)
    )


def plot_sample_cells_departures(tavg_filtered, tavg_departures):
    """Plot the last 3 years with and without the seasonal cycle at 16 cells."""
    chosen = _choose_spread_cells(tavg_filtered, n_lat=4, n_lon=4, n_cells=16)
    start_year, end_year = _last_three_year_bounds(tavg_filtered)
    recent = _select_years(tavg_filtered, start_year, end_year)
    recent_departures = _select_years(tavg_departures, start_year, end_year)
    dates = recent.time.values

    fig, axes = plt.subplots(4, 4, figsize=(20, 12), sharex=True)
    for ax, (lat_i, lon_i) in zip(axes.ravel(), chosen):
        raw = recent.isel(latitude=lat_i, longitude=lon_i)
        adjusted = recent_departures.isel(latitude=lat_i, longitude=lon_i)
        ax.plot(dates, raw.values, linewidth=0.6, label="with seasonal cycle")
        ax.plot(dates, adjusted.values, linewidth=0.6, label="seasonal cycle removed")
        ax.set_title(
            f"{float(raw.latitude):.1f}, {float(raw.longitude):.1f}",
            fontsize=8,
        )
    axes.ravel()[0].legend(fontsize=6)
    for ax in axes[-1, :]:
        ax.set_xlabel("Date")
        ax.tick_params(axis="x", labelrotation=45)
    fig.suptitle(
        f"Daily temperature with and without the seasonal cycle, {start_year}-{end_year}"
    )
    fig.tight_layout()
    _save_figure(fig, "tavg_last_3yr_16cells_seasonal_cycle.png")


def plot_sample_cells_daily(series, title, filename):
    """Plot a daily series at up to 16 cells already selected on (time, cell)."""
    dates = series.time.values

    fig, axes = plt.subplots(4, 4, figsize=(20, 12), sharex=True)
    for ax, k in zip(axes.ravel(), range(series.sizes["cell"])):
        cell = series.isel(cell=k)
        ax.plot(dates, cell.values, linewidth=0.6)
        ax.set_title(
            f"{float(cell.latitude):.1f}, {float(cell.longitude):.1f}",
            fontsize=8,
        )
    for ax in axes[-1, :]:
        ax.set_xlabel("Date")
        ax.tick_params(axis="x", labelrotation=45)
    for ax in axes[:, 0]:
        ax.set_ylabel("degree C")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, filename)


def plot_sample_cells_daily_fit(
    series,
    baseline,
    series_label,
    baseline_label,
    title,
    filename,
):
    """Plot a daily series and its baseline at up to 16 cells already selected on (time, cell)."""
    dates = series.time.values

    fig, axes = plt.subplots(4, 4, figsize=(20, 12), sharex=True)
    for ax, k in zip(axes.ravel(), range(series.sizes["cell"])):
        cell = series.isel(cell=k)
        fitted = baseline.isel(cell=k)
        ax.plot(dates, cell.values, linewidth=0.6, label=series_label)
        ax.plot(dates, fitted.values, linewidth=0.6, label=baseline_label)
        ax.set_title(
            f"{float(cell.latitude):.1f}, {float(cell.longitude):.1f}",
            fontsize=8,
        )
    axes.ravel()[0].legend(fontsize=6)
    for ax in axes[-1, :]:
        ax.set_xlabel("Date")
        ax.tick_params(axis="x", labelrotation=45)
    for ax in axes[:, 0]:
        ax.set_ylabel("K")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, filename)


def plot_departure_checks(
    tavg,
    series,
    baseline,
    departures,
    series_label,
    baseline_label,
):
    """Plot the fit and the daily departure at 16 spread-out land cells.

    Only the chosen cells over the last three years are read.
    """
    chosen = _choose_spread_land_cells(tavg, n_lat=4, n_lon=4, n_cells=16)
    start_year, end_year = _last_three_year_bounds(tavg)

    def recent(data):
        data = data.transpose("time", "cell").isel(cell=chosen)
        return _select_years(data, start_year, end_year).load()

    recent_series = recent(series)
    recent_baseline = recent(baseline)
    recent_departures = recent(departures)
    plot_sample_cells_daily_fit(
        recent_series,
        recent_baseline,
        series_label,
        baseline_label,
        f"{series_label} and {baseline_label}, {start_year}-{end_year}",
        "tavg_last_3yr_16cells_baseline.png",
    )
    plot_sample_cells_daily(
        recent_departures,
        f"Daily departure, {start_year}-{end_year}",
        "tavg_last_3yr_16cells_departures.png",
    )


def _cosine_cell_mean(field, latitude):
    """Return the cosine-weighted mean of the finite cells."""
    finite = np.isfinite(field)
    weights = np.cos(np.deg2rad(np.asarray(latitude, dtype=np.float64)))[:, None]
    weighted = np.where(finite, weights, 0.0)
    total = float(np.sum(weighted))
    if total == 0.0:
        return np.nan
    filled = np.where(finite, field, 0.0)
    return float(np.sum(filled * weighted) / total)


def _zonal_mean(field):
    """Return the mean across longitude at each latitude."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(field, axis=1)


def _cells_to_boxes(cells, degrees):
    """Place land-cell values into latitude-longitude boxes of ``degrees``.

    A cell alone in its box keeps its value. Cells that share a box are averaged.
    """
    latitude = np.asarray(cells.latitude.values, dtype=np.float64)
    longitude = np.asarray(cells.longitude.values, dtype=np.float64)
    values = np.asarray(cells.values, dtype=np.float64)
    lat_edges = np.arange(
        np.floor(np.nanmin(latitude) / degrees) * degrees,
        np.ceil(np.nanmax(latitude) / degrees) * degrees + degrees * 0.5,
        degrees,
    )
    lon_edges = np.arange(
        np.floor(np.nanmin(longitude) / degrees) * degrees,
        np.ceil(np.nanmax(longitude) / degrees) * degrees + degrees * 0.5,
        degrees,
    )
    n_lat = lat_edges.size - 1
    n_lon = lon_edges.size - 1
    lat_index = np.clip(np.digitize(latitude, lat_edges) - 1, 0, n_lat - 1)
    lon_index = np.clip(np.digitize(longitude, lon_edges) - 1, 0, n_lon - 1)
    total = np.zeros((n_lat, n_lon), dtype=np.float64)
    count = np.zeros((n_lat, n_lon), dtype=np.int64)
    finite = np.isfinite(values)
    np.add.at(total, (lat_index[finite], lon_index[finite]), values[finite])
    np.add.at(count, (lat_index[finite], lon_index[finite]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        coarse = np.where(count > 0, total / count, np.nan)
    return xr.DataArray(
        coarse,
        dims=("latitude", "longitude"),
        coords={
            "latitude": 0.5 * (lat_edges[:-1] + lat_edges[1:]),
            "longitude": 0.5 * (lon_edges[:-1] + lon_edges[1:]),
        },
        name=cells.name,
        attrs=dict(cells.attrs),
    )


def _cells_on_map(cells, box_degrees):
    """Place per-cell values on the boxes of ``box_degrees``, or on the source grid if it is None."""
    if box_degrees:
        return _cells_to_boxes(cells, box_degrees)
    return land_cells_to_grid(cells)


def _add_map(fig, position, field, cmap, vmin, vmax):
    """Add an Equal Earth map of a latitude-longitude field; return its axes and mesh."""
    ax = fig.add_subplot(*position, projection=ccrs.EqualEarth())
    mesh = ax.pcolormesh(
        field.longitude,
        field.latitude,
        np.ma.masked_invalid(np.asarray(field.values, dtype=np.float64)),
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.coastlines()
    return ax, mesh


def plot_period_means(metrics, box_degrees=None):
    """Map the mean over time of each variable and plot its zonal mean.

    With ``box_degrees`` the land cells are placed on boxes of that size. A cell
    alone in its box keeps its value, and cells that share a box are averaged.
    """
    names = list(metrics.data_vars)
    if not names:
        raise ValueError("The metric dataset has no variables.")
    fig = plt.figure(figsize=(11, 3.2 * len(names)), layout="constrained")
    metric_name = str(metrics.attrs.get("metric_name", names[0]))
    fig.suptitle(metric_name)
    for index, name in enumerate(names):
        metric = metrics[name]
        if "cell" in metric.dims:
            field = _cells_on_map(_cell_time_mean(metric), box_degrees)
        else:
            field = metric.mean(dim="time", skipna=True)
        values = np.asarray(field.values, dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size:
            vmin, vmax = np.percentile(finite, [2, 98])
        else:
            vmin, vmax = 0.0, 1.0
        if vmin == vmax:
            vmax = vmin + 1.0
        latitude = np.asarray(field.latitude.values, dtype=np.float64)
        ax, mesh = _add_map(
            fig, (len(names), 2, 2 * index + 1), field, "plasma", vmin, vmax
        )
        area = _cosine_cell_mean(values, latitude)
        ax.set_title(
            f"{metric.attrs.get('long_name', name)}: area mean {area:.2f}",
            fontsize=9,
        )
        fig.colorbar(mesh, ax=ax, shrink=0.8, label=metric.attrs.get("units", ""))
        zonal = fig.add_subplot(len(names), 2, 2 * index + 2)
        present = np.isfinite(values).any(axis=1)
        if np.any(present):
            rows = latitude[np.flatnonzero(present)]
            zonal.set_ylim(
                np.floor(rows.min() - 0.5),
                np.ceil(rows.max() + 0.5),
            )
        zonal.plot(_zonal_mean(values), latitude, color="#2a6fb0", lw=1.2)
        zonal.set_xlabel(f"zonal mean, {metric.attrs.get('units', '')}")
        zonal.set_ylabel("latitude")
        zonal.grid(color="#e7e7e7", lw=0.5)
    _save_figure(fig, f"period_means_{metric_name}.png")


def _colorbar_levels(vmin, vmax):
    """Return round ticks within [vmin, vmax]: the colour-bar ticks and the contour levels."""
    ticks = MaxNLocator(nbins=CONTOUR_MAX_TICKS).tick_values(vmin, vmax)
    return ticks[(ticks >= vmin - 1e-12) & (ticks <= vmax + 1e-12)]


def _increasing_axes(field):
    """Return the field with increasing latitude and longitude wrapped to -180...180.

    Contouring needs increasing axes, and a line that crosses 180 degrees would be
    drawn across the whole map. The source grid runs from 90 to -90 and from 0 to 360.
    """
    longitude = (field.longitude.values + 180.0) % 360.0 - 180.0
    return field.assign_coords(longitude=longitude).sortby("longitude").sortby("latitude")


def _contour_segments(latitude, longitude, field, levels):
    """Return the line pieces, shape (n, 2, 2) in longitude and latitude, of the contours at ``levels``."""
    generator = contourpy.contour_generator(longitude, latitude, np.ma.masked_invalid(field))
    pieces = [
        np.stack([line[:-1], line[1:]], axis=1)
        for level in levels
        for line in generator.lines(level)
    ]
    return np.concatenate(pieces + [np.empty((0, 2, 2))])


def _contour_significant(ax, field, significant, levels):
    """Draw the contours of ``field`` at ``levels`` only where the nearby box is significant.

    ``field`` and ``significant`` (1 where significant, 0 where not, missing where there
    is no p-value) share one regular grid with increasing axes. The field is contoured
    once, and each piece of line is kept if the box nearest its midpoint is significant.
    """
    latitude = field.latitude.values
    longitude = field.longitude.values
    pieces = _contour_segments(latitude, longitude, field.values, levels)
    middle = pieces.mean(axis=1)
    row = np.rint((middle[:, 1] - latitude[0]) / (latitude[1] - latitude[0])).astype(int)
    column = np.rint((middle[:, 0] - longitude[0]) / (longitude[1] - longitude[0])).astype(int)
    flag = significant.values[
        np.clip(row, 0, latitude.size - 1), np.clip(column, 0, longitude.size - 1)
    ]
    keep = flag > 0.5  # missing p-values give False
    if not keep.any():
        return
    projected = ax.projection.transform_points(
        ccrs.PlateCarree(), pieces[keep, :, 0], pieces[keep, :, 1]
    )[..., :2]
    ax.add_collection(
        LineCollection(
            projected,
            colors=SIGNIFICANT_CONTOUR_COLOR,
            linewidths=SIGNIFICANT_CONTOUR_WIDTH,
            linestyles="solid",
        ),
        autolim=False,
    )


def _trend_notes(result):
    """Return the text that sums up the significance of one trend map."""
    a = result.attrs
    if a.get("regression_scale", "daily") == "annual":
        header = (
            "Regression of the yearly mean of the metric\n"
            "on the calendar-year global mean temperature\n"
            "(land and ocean).\n"
            f"Years used: {a['first_year']} to {a['last_year']} ({a['n_years']} years).\n"
        )
    else:
        header = (
            "Daily regression on the centered 365-day\n"
            "global mean temperature (land and ocean).\n"
            f"Days used: {a['first_day']} to {a['last_day']}\n"
            f"({a['n_years']} whole years in the shuffle test).\n"
        )
    return (
        header
        + "\n"
        f"p <= 0.05 on {a['area_p']:.0%} of the area\n"
        f"({a['area_p_pos']:.0%} positive slope, {a['area_p_neg']:.0%} negative).\n"
        f"Chance alone, 95th percentile: {a['chance_95pct']:.0%}.\n"
        f"Field p-value: {a['field_p']:.3f}.\n"
        f"FDR (q = 0.10): {a['area_fdr']:.0%} of the area.\n"
        f"Mean year-to-year correlation: {a['mean_rho']:.2f}.\n"
        f"Mean effective number of years: {a['mean_n_eff']:.0f}.\n"
        "\n"
        "Purple contours (at the colour-bar ticks) are\n"
        "drawn only where p <= 0.05 (whole-year shuffles,\n"
        "widened for year-to-year correlation).\n"
        "Areas are weighted by cos(latitude)."
    )


def plot_warming_trend_relationship(result, box_degrees=None):
    """Map the slope on global temperature and the slope as a percentage of the mean.

    The slope is contoured at the colour-bar ticks, with lines drawn only where
    p <= 0.05. The percentage is the slope divided by the size of the mean, so a
    colder cold-side metric shows as negative; it is left out for ``warm_excess``, whose
    mean is near zero. The mean itself is mapped by ``plot_period_means``. The page
    goes into the figure book.
    """
    metric_name = str(result.attrs["metric_name"])
    units = result.attrs["metric_units"]
    p = result["p"]
    significant = p.copy(data=np.where(np.isfinite(p.values), p.values <= 0.05, np.nan))
    flags = _increasing_axes(_cells_on_map(significant, box_degrees))
    panels = [(result["slope"], f"Slope on global mean temperature, {units} per K")]
    if metric_name != "warm_excess":
        percent = result["rel_slope"].copy(data=100 * result["rel_slope"].values)
        panels.append((percent, "Slope as % of the size of the mean, per K"))
    fig = plt.figure(figsize=(5.5 * len(panels) + 3.5, 4.5), layout="constrained")
    scale = result.attrs.get("regression_scale", "daily")
    fig.suptitle(
        f"{metric_name}: {result.attrs['metric_long_name']} ({scale} regression)", fontsize=10
    )
    grid = fig.add_gridspec(1, len(panels) + 1, width_ratios=[1] * len(panels) + [0.55])
    for index, (cells, title) in enumerate(panels):
        field = _cells_on_map(cells, box_degrees)
        finite = np.asarray(field.values, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        vmax = float(np.percentile(np.abs(finite), 98)) if finite.size else 0.0
        vmax = vmax if vmax > 0 else 1.0
        levels = _colorbar_levels(-vmax, vmax)
        ax, mesh = _add_map(fig, (grid[0, index],), field, "RdBu_r", -vmax, vmax)
        _contour_significant(ax, _increasing_axes(field), flags, levels)
        ax.set_title(title, fontsize=9)
        fig.colorbar(mesh, ax=ax, shrink=0.8, orientation="horizontal", pad=0.05, ticks=levels)
    notes = fig.add_subplot(grid[0, len(panels)])
    notes.axis("off")
    notes.text(0.0, 1.0, _trend_notes(result), va="top", ha="left", fontsize=9)
    _save_figure(fig, f"warming_trend_{scale}_{metric_name}.png")


def _comparison_notes(first, second, first_label, second_label, comparison, unit_text):
    """Return the text that sums up the comparison of two regressions."""
    shares = comparison["shares"]
    return (
        f"Slopes of the {first.attrs['n_years']} whole years ({first_label}) and the\n"
        f"{second.attrs['n_years']} years ({second_label}), {unit_text}\n"
        "per K of global mean temperature.\n"
        "Cells weighted by cos(latitude).\n"
        "\n"
        f"Pattern correlation of the slopes: {comparison['correlation']:.2f}\n"
        f"Slope of {second_label} on {first_label} slopes: {comparison['ratio']:.2f}\n"
        "\n"
        "Area with p <= 0.05:\n"
        f"  in both:        {shares['both']:.1%}\n"
        f"  {first_label} only: {shares['first_only']:.1%}\n"
        f"  {second_label} only: {shares['second_only']:.1%}\n"
        f"  in neither:     {shares['neither']:.1%}\n"
        f"Same sign where both are significant: {comparison['same_sign']:.0%}\n"
        "\n"
        f"Field p-value: {first_label} {first.attrs['field_p']:.3f}, "
        f"{second_label} {second.attrs['field_p']:.3f}\n"
        f"Mean year-to-year correlation: {first_label} {first.attrs['mean_rho']:.2f}, "
        f"{second_label} {second.attrs['mean_rho']:.2f}"
    )


def plot_trend_comparison(first, second, first_label, second_label, field="slope"):
    """Compare two regressions of one metric: slopes, p-values and shares.

    ``field`` is ``slope`` (in the units of the metric per K) or ``rel_slope`` (in % per K,
    for two metrics of different units). Left, each cell's slope in the first regression
    against the second; middle, the two p-values (clipped at 1e-4); right, the numbers.
    Colours show where p <= 0.05: in both, in the first only, in the second only, or in
    neither. The page goes into the figure book.
    """
    first_name = str(first.attrs["metric_name"])
    second_name = str(second.attrs["metric_name"])
    if field == "rel_slope":
        factor, unit_text = 100.0, "% per K"
    else:
        factor, unit_text = 1.0, f"{first.attrs['metric_units']} per K"
    comparison = compare_trends(first, second, field)
    category = comparison["category"]
    slope_1, slope_2 = factor * first[field].values, factor * second[field].values
    p_1, p_2 = first["p"].values, second["p"].values
    classes = (
        (0, "0.6", "in neither"),
        (1, "darkorange", f"{first_label} only"),
        (2, "teal", f"{second_label} only"),
        (3, SIGNIFICANT_CONTOUR_COLOR, "both"),
    )
    fig = plt.figure(figsize=(15, 4.8), layout="constrained")
    fig.suptitle(
        f"{first_name} ({first_label}) and {second_name} ({second_label}): "
        "regression on global mean temperature",
        fontsize=10,
    )
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9])
    slopes = fig.add_subplot(grid[0, 0])
    pvalues = fig.add_subplot(grid[0, 1])
    for code, color, label in classes:  # in order, so that the significant cells lie on top
        chosen = category == code
        keywords = dict(s=6, color=color, alpha=0.6, rasterized=True)
        slopes.scatter(slope_1[chosen], slope_2[chosen], label=f"{label} ({chosen.sum()})", **keywords)
        pvalues.scatter(np.clip(p_1[chosen], 1e-4, 1), np.clip(p_2[chosen], 1e-4, 1), **keywords)
    largest = np.nanmax(np.abs(np.concatenate([slope_1, slope_2])))
    largest = largest if np.isfinite(largest) and largest > 0 else 1.0
    slopes.plot([-largest, largest], [-largest, largest], color="black", lw=0.6)
    slopes.axhline(0, color="0.8", lw=0.5)
    slopes.axvline(0, color="0.8", lw=0.5)
    slopes.set_xlabel(f"{first_name} ({first_label}), {unit_text}")
    slopes.set_ylabel(f"{second_name} ({second_label}), {unit_text}")
    slopes.set_title("Slope of each cell", fontsize=9)
    slopes.legend(fontsize=7, frameon=False, title="p <= 0.05 in")
    pvalues.set_xscale("log")
    pvalues.set_yscale("log")
    pvalues.plot([1e-4, 1], [1e-4, 1], color="black", lw=0.6)
    pvalues.axvline(0.05, color="0.5", lw=0.6, ls="--")
    pvalues.axhline(0.05, color="0.5", lw=0.6, ls="--")
    pvalues.set_xlabel(f"p, {first_label}")
    pvalues.set_ylabel(f"p, {second_label}")
    pvalues.set_title("p-value of each cell", fontsize=9)
    notes = fig.add_subplot(grid[0, 2])
    notes.axis("off")
    text = _comparison_notes(first, second, first_label, second_label, comparison, unit_text)
    notes.text(0.0, 1.0, text, va="top", ha="left", fontsize=9)
    _save_figure(fig, f"trend_comparison_{second_name}.png")


def plot_global_temperature(warming_trend):
    """Plot the daily global mean and its centered 365-day mean."""
    annual = centered_annual_mean(warming_trend)
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    ax.plot(
        warming_trend.time.values,
        warming_trend.values,
        lw=0.4,
        color="#bbbbbb",
        label="daily global mean",
    )
    ax.plot(
        annual.time.values,
        annual.values,
        lw=1.2,
        color="#2a6fb0",
        label="centered 365-day mean",
    )
    ax.set_ylabel("K")
    ax.legend(frameon=False)
    ax.set_title("Area-weighted global mean temperature")
    _save_figure(fig, "global_temperature.png")


def plot_sample_cells_annual_fit(
    tavg_filtered,
    series,
    baseline,
    series_label,
    baseline_label,
    title,
    filename,
):
    """Plot annual means of a series and its fitted baseline at 16 cells."""
    chosen = _choose_spread_cells(tavg_filtered, n_lat=4, n_lon=4, n_cells=16)
    series_annual = series.groupby("time.year").mean()
    baseline_annual = baseline.groupby("time.year").mean()
    years = series_annual.year.values

    fig, axes = plt.subplots(4, 4, figsize=(20, 12), sharex=True)
    for ax, (lat_i, lon_i) in zip(axes.ravel(), chosen):
        cell = series_annual.isel(latitude=lat_i, longitude=lon_i)
        fitted = baseline_annual.isel(latitude=lat_i, longitude=lon_i)
        ax.plot(years, cell.values, linewidth=1.0, label=series_label)
        ax.plot(years, fitted.values, linewidth=1.0, label=baseline_label)
        ax.set_title(
            f"{float(cell.latitude):.1f}, {float(cell.longitude):.1f}",
            fontsize=8,
        )
    axes.ravel()[0].legend(fontsize=6)
    for ax in axes[-1, :]:
        ax.set_xlabel("Year")
    for ax in axes[:, 0]:
        ax.set_ylabel("K")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, filename)


def _seasonal_anomaly_curves(tavg_filtered, tavg_departures, chosen, start_year, end_year):
    """Return the mean raw and adjusted seasonal anomaly at each chosen cell."""
    recent = tavg_filtered.sel(
        time=(tavg_filtered.time.dt.year >= start_year)
        & (tavg_filtered.time.dt.year <= end_year)
    )
    recent_departures = tavg_departures.sel(
        time=(tavg_departures.time.dt.year >= start_year)
        & (tavg_departures.time.dt.year <= end_year)
    )
    day_index = _day_of_year_index(recent.time)
    years = np.asarray(recent.time.dt.year.values)
    curves = []
    for lat_i, lon_i in chosen:
        raw = recent.isel(latitude=lat_i, longitude=lon_i).values
        adjusted = recent_departures.isel(latitude=lat_i, longitude=lon_i).values
        raw_anomaly = np.array(raw, dtype=float, copy=True)
        adjusted_anomaly = np.array(adjusted, dtype=float, copy=True)
        for year in np.unique(years):
            this_year = years == year
            annual_mean = raw_anomaly[this_year].mean()
            raw_anomaly[this_year] -= annual_mean
            adjusted_anomaly[this_year] -= annual_mean
        raw_mean = np.array(
            [raw_anomaly[day_index == day].mean() for day in range(365)]
        )
        adjusted_mean = np.array(
            [adjusted_anomaly[day_index == day].mean() for day in range(365)]
        )
        latitude = float(recent.latitude.values[lat_i])
        longitude = float(recent.longitude.values[lon_i])
        curves.append((latitude, longitude, raw_mean, adjusted_mean))
    return curves


def _draw_seasonal_anomaly(curves, start_year, end_year, ylim, filename, period_name):
    """Draw one seasonal-anomaly figure with a shared y-axis."""
    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    fig, axes = plt.subplots(4, 4, figsize=(20, 12), sharex=True, sharey=True)
    for ax, (latitude, longitude, raw_mean, adjusted_mean) in zip(axes.ravel(), curves):
        ax.axhline(0, color="0.5", linewidth=0.6)
        ax.plot(
            np.arange(365),
            raw_mean,
            color="tab:blue",
            linewidth=0.8,
            label="with seasonal cycle",
        )
        ax.plot(
            np.arange(365),
            adjusted_mean,
            color="tab:orange",
            linewidth=0.8,
            label="seasonal cycle removed",
        )
        ax.set_ylim(ylim)
        ax.set_title(f"{latitude:.1f}, {longitude:.1f}", fontsize=8)
    axes.ravel()[0].legend(fontsize=6)
    for ax in axes[-1, :]:
        ax.set_xticks(MONTH_START)
        ax.set_xticklabels(month_labels, fontsize=6, rotation=45)
        ax.set_xlabel("Calendar date")
    for ax in axes[:, 0]:
        ax.set_ylabel("degree C, symmetric log")
    fig.suptitle(
        f"Mean seasonal anomaly, {period_name}, {start_year}-{end_year}"
    )
    fig.tight_layout()
    _save_figure(fig, filename)


def plot_sample_cells_seasonal_anomaly(tavg_filtered, tavg_departures):
    """Plot the first and last 10-year mean seasonal anomalies on one y-scale."""
    chosen = _choose_spread_cells(tavg_filtered, n_lat=4, n_lon=4, n_cells=16)
    first_year = int(tavg_filtered.time.dt.year.min())
    last_year = int(tavg_filtered.time.dt.year.max())
    periods = [
        (
            first_year,
            first_year + 9,
            "tavg_first_10yr_16cells_seasonal_anomaly.png",
            "first 10 years",
        ),
        (
            last_year - 9,
            last_year,
            "tavg_last_10yr_16cells_seasonal_anomaly.png",
            "last 10 years",
        ),
    ]
    period_curves = [
        (
            start_year,
            end_year,
            filename,
            period_name,
            _seasonal_anomaly_curves(
                tavg_filtered, tavg_departures, chosen, start_year, end_year
            ),
        )
        for start_year, end_year, filename, period_name in periods
    ]
    values = [
        series
        for _, _, _, _, curves in period_curves
        for _, _, raw_mean, adjusted_mean in curves
        for series in (raw_mean, adjusted_mean)
    ]
    limit = float(np.nanmax(np.abs(np.concatenate(values))))
    margin = 0.05 * limit
    ylim = (-limit - margin, limit + margin)
    for start_year, end_year, filename, period_name, curves in period_curves:
        _draw_seasonal_anomaly(
            curves,
            start_year,
            end_year,
            ylim,
            filename,
            period_name,
        )

