"""Subtract a tricube-weighted moving mean from raw daily land temperature.

The input is the (time, cell) land series. Cells are processed in blocks, and
only the departures are saved. The baseline is temperature minus departures.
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
DEPARTURE_NAME = "tavg_weighted_mean_departures"


def _departure_path(data_source, detrending_scale):
    """Return the saved weighted-mean departures file."""
    return OUTPUT_DIR / f"{data_source}_one_step_departures_{detrending_scale}.nc"


def one_step_detrending(data_source, tavg, detrending_scale):
    """Subtract a tricube-weighted moving mean from raw land temperature.

    ``tavg`` is the (time, cell) land series. ``detrending_scale`` is the
    centered window in time steps, for example 49, and must be a positive odd
    integer. Every step in the window has positive tricube weight, with
    bandwidth ``(window + 1) / 2``. On the first and last ``(window - 1) / 2``
    steps, the window is truncated and the weights are renormalized.

    The departures are read from or written to
    ``output/{data_source}_one_step_departures_{detrending_scale}.nc``
    as float32. The baseline is not saved; see ``load_one_step_baseline``.
    """
    if not data_source:
        raise ValueError("one_step_detrending needs a data_source.")
    path = _departure_path(data_source, detrending_scale)
    if not path.exists():
        write_weighted_mean_departures(
            path,
            tavg,
            detrending_scale,
            DEPARTURE_NAME,
            "Departure from the tricube-weighted moving mean",
        )
    return open_departures(path, DEPARTURE_NAME)


def load_one_step_baseline(data_source, detrending_scale, tavg):
    """Return the weighted-mean baseline as temperature minus departures.

    Nothing is loaded here. Both series are split into blocks of cells, so only
    the cells that are used later are read.
    """
    path = _departure_path(data_source, detrending_scale)
    if not path.exists():
        raise FileNotFoundError(f"Departures file was not found: {path}")
    departures = open_departures(path, DEPARTURE_NAME)
    return baseline_from_departures(tavg, departures, "tavg_weighted_mean_baseline")
