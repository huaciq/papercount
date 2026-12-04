"""Evidence for inclined liner boundaries and distributed corrugation response."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def inclined_liner_profile(bright, valid):
    """Measure long bright paths over a small range of residual liner slopes."""
    height, width = bright.shape
    expanded = cv2.dilate(bright.astype(np.uint8), np.ones((5, 1), np.uint8))
    expanded *= valid
    kernel = np.ones((1, max(15, round(.36*width))), np.uint8)
    coverage = np.zeros(height)
    tilt = np.zeros(height)
    for slope in np.linspace(-.16, .16, 17):
        shear = np.array([[1., 0., 0.], [-slope, 1., slope*(width-1)/2]])
        straight = cv2.warpAffine(expanded, shear, (width, height), flags=cv2.INTER_NEAREST)
        long = cv2.morphologyEx(straight, cv2.MORPH_OPEN, kernel,
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
        support = long.mean(axis=1)
        improved = support > coverage
        coverage[improved] = support[improved]
        tilt[improved] = slope
    return coverage, tilt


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
