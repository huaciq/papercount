"""Evidence for inclined liner boundaries and distributed corrugation response."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def inclined_liner_profile(bright, valid, row_range=None):
    """Measure long bright paths over a small range of residual liner slopes."""
    return liner_profiles(bright, valid, row_range=row_range)[0]


def liner_profiles(bright, valid, *, shaded=None, row_range=None, parallel=False):
    """Open nested intensity masks together, using their original thresholds.

    Dilation and erosion are max/min, so thresholding their result at 1 or
    2 is equivalent to processing the two binary masks separately.
    """
    height, width = bright.shape
    levels = bright.astype(np.uint8)
    if shaded is not None:
        levels += shaded
    expanded = cv2.dilate(levels, np.ones((5, 1), np.uint8))
    expanded *= valid
    length = max(15, round(.36*width))
    first, stop = row_range if row_range is not None else (0, height)
    profiles = [(np.zeros(height), np.zeros(height)) for _ in range(1 if shaded is None else 2)]
    if first >= stop or width < length:
        return profiles
    kernel = np.ones((1, length), np.uint8)
    slopes = np.linspace(-.16, .16, 17)

    def measure(slope):
        # The two extra output columns are outside the source and hence
        # zero. One zero on each side suffices for the min pass; the max
        # pass already uses zero outside. This keeps the fast OpenCV path.
        shear = np.array([[1., 0., 1.], [-slope, 1., slope*(width-1)/2-first]])
        straight = cv2.warpAffine(expanded, shear, (width+2, stop-first), flags=cv2.INTER_NEAREST)
        opened = cv2.morphologyEx(straight, cv2.MORPH_OPEN, kernel)[:, 1:-1]
        total = cv2.reduce(opened, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        if shaded is None:
            return (total,)
        high = cv2.reduce((opened == 2).view(np.uint8), 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        return high, total-high

    workers = min(4, cv2.getNumThreads()) if parallel and 100_000 <= expanded.size <= 2_000_000 else 1
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            measurements = list(pool.map(measure, slopes))
    else:
        measurements = map(measure, slopes)
    segment = slice(first, stop)
    for slope, counts in zip(slopes, measurements):
        for (coverage, tilt), count in zip(profiles, counts):
            support = count/width
            improved = support > coverage[segment]
            coverage[segment][improved] = support[improved]
            tilt[segment][improved] = slope
    return profiles


def horizontal_wave_extent(mass, signed_signal):
    """Discount texture or burr responses concentrated in a few columns."""
    width = len(mass)
    effective = float(mass.sum()**2/max(width*float(mass@mass), 1e-9))
    smooth = gaussian_filter1d(signed_signal.astype(float), 3.)
    threshold = max(.22*float(np.percentile(np.abs(smooth), 90)), 1e-8)
    minimum_run = max(3, round(.024*width))
    support = 0
    for direction in (1, -1):
        mask = direction*smooth > threshold
        changes = np.diff(np.r_[False, mask, False].astype(np.int8))
        lengths = np.flatnonzero(changes == -1)-np.flatnonzero(changes == 1)
        support += int(lengths[lengths >= minimum_run].sum())
    return dict(effective_columns=effective, sustained_slope_fraction=support/width)


def eligible_for_recovery(band, activity_floor):
    """Keep weakly periodic bands only if their raw extent already passed."""
    repeat_reasons = {'no_repeated_alternating_slopes', 'no_coherent_repeated_wave'}
    reasons = set(band['reasons'])
    if band.get('mean_wave_activity', 0.) >= .75*activity_floor:
        reasons.discard('weak_oblique_wave_activity')
    return bool(band['reasons'] and reasons <= repeat_reasons and band['effective_columns'] >= .46
                and band['sustained_slope_fraction'] >= .48)
