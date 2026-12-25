"""Validate proposed cuts against aligned, unenhanced strip signals."""
import numpy as np


def agreeing_strips(votes, pitch):
    """Require two distinct strips to locate the same trough."""
    tolerance = max(1, round(.12 * pitch))
    best = []
    for vote in votes:
        matches = [v for v in votes if abs(v['row'] - vote['row']) <= tolerance]
        if len({v['strip'] for v in matches}) >= 2 and len(matches) > len(best):
            best = matches
    return best


def has_gray_seam(signals, cut, pitch):
    """Look for a dark trough near the proposed cut in multiple strips."""
    radius = max(1, round(.18 * pitch))
    rows = np.arange(max(1, cut - radius), min(signals.shape[1] - 1, cut + radius + 1))
    gray = signals[:, rows]
    is_trough = (gray <= signals[:, rows - 1]) & (gray <= signals[:, rows + 1])
    above = np.maximum.accumulate(signals, axis=1)
    below = np.maximum.accumulate(signals[:, ::-1], axis=1)[:, ::-1]
    prominence = np.minimum(above[:, rows - 1], below[:, rows + 1]) - gray
    threshold = np.maximum(2., .035 * np.ptp(signals, axis=1, keepdims=True))
    supported = is_trough & (prominence >= threshold)
    # Residual tilt can put valid troughs on opposite sides of the search window.
    # Count each strip once, even if it contains several local minima.
    return bool(np.count_nonzero(np.any(supported, axis=1)) >= 2)
