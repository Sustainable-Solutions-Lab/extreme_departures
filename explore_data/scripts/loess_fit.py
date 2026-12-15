"""Local-linear LOESS baseline for a daily grid.

The default neighborhood is 25 years of daily observations. Pass another odd
neighborhood to use a shorter window. Robust reweighting is not applied.
"""

import numpy as np
from scipy.signal import fftconvolve

NEIGHBORHOOD = 25 * 365
HALF = (NEIGHBORHOOD - 1) // 2
CHUNK_CELLS = 4000


def neighborhood_steps(detrending_scale):
    """Return a centered window length in time steps.

    The count is the full window, with the target at the middle step. It must
    be a positive odd integer, such as 31 days or 31 hours.
    """
    if isinstance(detrending_scale, bool) or not isinstance(
        detrending_scale, (int, np.integer)
    ):
        raise ValueError(
            "detrending_scale must be a positive odd integer, such as 31: "
            f"{detrending_scale}"
        )
    count = int(detrending_scale)
    if count < 1 or count % 2 == 0:
        raise ValueError(
            "detrending_scale must be a positive odd integer, such as 31: "
            f"{detrending_scale}"
        )
    return count


def _tricube(offsets, scale):
    """Return tricube weights. The weight is zero at the edge of the neighborhood."""
    weights = np.zeros(offsets.shape, dtype=np.float64)
    if scale == 0:
        weights[...] = 1.0
        return weights
    inside = np.abs(offsets) < scale
    unit = np.abs(offsets[inside]) / scale
    weights[inside] = (1.0 - unit**3) ** 3
    return weights


def _fitted_weights(offsets):
    """Return weights whose dot product with y is the local-line value at offset zero."""
    scale = float(np.max(np.abs(offsets)))
    weights = _tricube(offsets, scale)
    if scale == 0:
        return weights
    total = weights.sum()
    first = np.dot(weights, offsets)
    second = np.dot(weights, offsets * offsets)
    denominator = total * second - first * first
    return (second * weights - first * weights * offsets) / denominator


def _edge_matrix(targets, window_start, window_length):
    """Build the local-line weight matrix for targets that share one window."""
    rows = []
    window = np.arange(window_start, window_start + window_length)
    for target in targets:
        rows.append(_fitted_weights(window - target))
    return np.vstack(rows)


def _interior_kernel(half):
    """Return the symmetric tricube kernel, normalized so it sums to one."""
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    weights = _tricube(offsets, half)
    return weights / weights.sum()


def _baseline_weights(n_time, neighborhood=NEIGHBORHOOD):
    """Return the shared local-line weights for a record of this length."""
    half = (neighborhood - 1) // 2
    if n_time <= neighborhood:
        return _edge_matrix(np.arange(n_time), 0, n_time), None, None
    kernel = _interior_kernel(half)
    left = _edge_matrix(np.arange(half), 0, neighborhood)
    right = _edge_matrix(
        np.arange(n_time - half, n_time),
        n_time - neighborhood,
        neighborhood,
    )
    return kernel, left, right


def _apply_baseline_weights(values, weights, neighborhood=NEIGHBORHOOD):
    """Apply precomputed weights to columns of shape (time, cells)."""
    kernel, left, right = weights
    n_time, n_cells = values.shape
    if left is None:
        return kernel @ values
    half = (neighborhood - 1) // 2
    baseline = np.empty((n_time, n_cells), dtype=np.float64)
    for start in range(0, n_cells, CHUNK_CELLS):
        stop = start + CHUNK_CELLS
        chunk = values[:, start:stop]
        interior = fftconvolve(chunk, kernel[:, None], mode="valid")
        baseline[:half, start:stop] = left @ chunk[:neighborhood]
        baseline[half : n_time - half, start:stop] = interior
        baseline[n_time - half :, start:stop] = right @ chunk[-neighborhood:]
    return baseline


def _subtract_baseline(ordered, neighborhood=NEIGHBORHOOD):
    """Return departures and the LOESS baseline at every complete grid cell."""
    values = np.asarray(ordered.values)
    n_time, n_lat, n_lon = values.shape
    departures = np.full((n_time, n_lat, n_lon), np.nan, dtype=np.float64)
    baseline = np.full((n_time, n_lat, n_lon), np.nan, dtype=np.float64)
    cell_index = np.flatnonzero(np.isfinite(values).all(axis=0).ravel())
    if cell_index.size == 0:
        return departures, baseline
    raw = values.reshape(n_time, -1)
    flat_departures = departures.reshape(n_time, -1)
    flat_baseline = baseline.reshape(n_time, -1)
    weights = _baseline_weights(n_time, neighborhood)
    for start in range(0, cell_index.size, CHUNK_CELLS):
        cols = cell_index[start : start + CHUNK_CELLS]
        chunk = np.asarray(raw[:, cols], dtype=np.float64)
        fitted = _apply_baseline_weights(chunk, weights, neighborhood)
        flat_baseline[:, cols] = fitted
        flat_departures[:, cols] = chunk - fitted
    return departures, baseline
