"""Subtract a tricube-weighted moving mean from the seasonally adjusted land series.

The window, weights, and truncated ends match the one-step baseline. The
seasonal cycle is removed before this step and is not removed again. Cells are
processed in blocks, and only the departures are saved. The baseline is the
seasonally adjusted series minus the departures.
"""

from pathlib import Path

from scripts.weighted_mean import (
    baseline_from_departures,
    open_departures,
    write_weighted_mean_departures,
)

OUTPUT_DIR = Path(
    "/Users/duanlei/Desktop/File/Research/Github_local/DataCenter"
    "/extreme_departures/output"
)
DEPARTURE_NAME = "tavg_two_step_weighted_mean_departures"


def _departure_path(data_source, detrending_scale):
    """Return the saved two-step departures file."""
    return OUTPUT_DIR / f"{data_source}_two_step_departures_{detrending_scale}.nc"


def long_term_trend(data_source, series, detrending_scale):
    """Subtract a tricube-weighted moving mean from the seasonally adjusted series.

    ``series`` is the (time, cell) seasonally adjusted land series.
    ``detrending_scale`` is the centered window in time steps, for example 49,
    and must be a positive odd integer. Every step in the window has positive
    tricube weight, with bandwidth ``(window + 1) / 2``. On the first and last
    ``(window - 1) / 2`` steps, the window is truncated and the weights are
    renormalized.

    The departures are read from or written to
    ``output/{data_source}_two_step_departures_{detrending_scale}.nc``
    as float32. The baseline is not saved; see ``load_long_term_trend``.
    """
    if not data_source:
        raise ValueError("long_term_trend needs a data_source.")
    path = _departure_path(data_source, detrending_scale)
    if not path.exists():
        write_weighted_mean_departures(
            path,
            series,
            detrending_scale,
            DEPARTURE_NAME,
            "Departure of the seasonally adjusted series from its tricube-weighted moving mean",
        )
    return open_departures(path, DEPARTURE_NAME)


def load_long_term_trend(data_source, detrending_scale, series):
    """Return the weighted-mean baseline as the adjusted series minus departures.

    Nothing is loaded here. Both series are split into blocks of cells, so only
    the cells that are used later are read.
    """
    path = _departure_path(data_source, detrending_scale)
    if not path.exists():
        raise FileNotFoundError(f"Departures file was not found: {path}")
    departures = open_departures(path, DEPARTURE_NAME)
    return baseline_from_departures(
        series, departures, "tavg_two_step_weighted_mean_baseline"
    )
