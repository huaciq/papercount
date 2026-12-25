"""Measure parallel bright paper edges in a single narrow camera scan.

The longitudinal coordinate always uses native sensor pixels. A station is a
small group of adjacent scan lines. Local registration follows a given layer
from station to station, without a frame-wide angle or pitch correction.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


# Nine rows retain hairline seams while averaging grain on a single scan line.
STEP = 9


@dataclass
class Profiles:
    start: int
    stations: np.ndarray
    sharp: np.ndarray
    smooth: np.ndarray
    mapping: np.ndarray
    aligned: np.ndarray
    signal: np.ndarray
    peaks: np.ndarray
    prominence: np.ndarray
    cuts: np.ndarray
    pitch: float
    coverage: np.ndarray
    glare_fraction: float = 0.
    overexposed: bool = False


def _slope_prior(aperture, scale):
    """Estimate drift per station before matching the repeating pattern.

    A sheet can move by half a pitch over nine rows. Measure its direction
    on three-row slices so a neighboring layer cannot win a near tie in SSD.
    """
    slices = aperture.reshape(-1, 3, aperture.shape[1]).mean(axis=1, dtype=np.float32)
    local = cv2.GaussianBlur(slices * np.float32(scale), (5, 1), .65)
    gx = cv2.Sobel(local, cv2.CV_32F, 1, 0, ksize=1, scale=.5)
    gx = .5 * (gx[:-1] + gx[1:])
    gy = np.diff(local, axis=0)

    def average(values):
        return cv2.GaussianBlur(values, (37, 9), 6., sigmaY=2.)

    # Least squares optical flow with a noise floor in featureless areas.
    drift = np.clip(-average(gx * gy) / (average(gx * gx) + 40.), -1.05, 1.05)
    return drift[1:-1:3] + drift[2::3] + drift[3::3]


def _displacements(profiles, prior):
    """Local least squares displacement between two neighboring stations."""
    first, second = profiles[:-1], profiles[1:]
    # Search less than a typical layer. Work in the padded scan so rows from
    # the opposite end of the sensor cannot participate in matching.
    radius = 3
    padded = cv2.copyMakeBorder(second, 0, 0, radius, radius, cv2.BORDER_REPLICATE)
    shifts = np.arange(-radius, radius + 1, dtype=np.float32)
    costs = np.stack([
        cv2.GaussianBlur((first - padded[:, k:k + first.shape[1]]) ** 2, (31, 1), 5.)
        for k in range(len(shifts))
    ])
    # Prefer small shifts in blank areas and break near-ties in repeating runs.
    offsets = shifts[:, None, None]
    # Station averages suppress sensor noise. A large fixed penalty would
    # pin a dim, isolated end sheet to zero motion.
    costs += (.004 * offsets ** 2 + .02 * (offsets - prior) ** 2) * (costs.mean(axis=0) + 45.)
    best = costs.argmin(axis=0)
    rows = np.arange(len(first))[:, None]
    cols = np.arange(first.shape[1])
    left = costs[np.maximum(best - 1, 0), rows, cols]
    right = costs[np.minimum(best + 1, 2 * radius), rows, cols]
    center = costs[best, rows, cols]
    delta = shifts[best] + .5 * (left - right) / (left + right - 2 * center + 1e-4)
    return cv2.GaussianBlur(delta, (13, 1), 2.)


def _station_map(profiles, prior):
    """Map center-line positions to ordered native positions in each slice."""
    motion = _displacements(profiles, prior)
    n, length = profiles.shape
    center = n // 2
    axis = np.arange(length, dtype=np.float32)
    mapping = np.empty_like(profiles)
    mapping[center] = axis
    for direction, stop in ((1, n), (-1, -1)):
        for j in range(center + direction, stop, direction):
            previous = mapping[j - direction]
            field = motion[min(j, j - direction)]
            shift = np.interp(previous, axis, field)
            if direction < 0:
                shift = np.interp(previous - shift, axis, field)
            candidate = previous + direction * shift
            # Keep the same paper order even through partial occlusions.
            if np.min(np.diff(candidate)) < .22:
                residual = candidate - .22 * axis
                upper = np.maximum.accumulate(residual)
                lower = np.minimum.accumulate(residual[::-1])[::-1]
                candidate = .5 * (upper + lower) + .22 * axis
            mapping[j] = candidate
    return mapping


def _relief(signal):
    """A ridge must be brighter than both of its flanks in this station."""
    window = np.ones((1, 4), np.uint8)
    left = cv2.erode(signal, window, anchor=(3, 0))
    right = cv2.erode(signal, window, anchor=(0, 0))
    contrast = np.zeros_like(signal)
    contrast[:, 1:-1] = signal[:, 1:-1] - np.maximum(left[:, :-2], right[:, 2:])
    return np.maximum(contrast, 0.)


def measure_profiles(scan):
    """Return evidence only for resolved, repeated edges on a dark background."""
    cross, length = scan.shape
    n = cross // STEP
    n -= 1 - n % 2
    if n < 17 or length >= 32767:
        return None
    # Bound the working aperture on wide captures. The counting axis is
    # always searched in full, including single faces outside the main stack.
    n = min(n, 61)
    offset = (cross - n * STEP) // 2
    aperture = scan[offset:offset + n * STEP]
    # Decimate across the sheets, never along the counting axis. Sampling
    # every eighth column can land entirely in the gaps at an 8 px pitch.
    black, white = np.percentile(aperture[::STEP, :], [5, 99.5])
    if white - black < .4 * np.iinfo(scan.dtype).max or black > .1 * white:
        return None
    stations = offset + np.arange(n) * STEP + STEP // 2
    signals = aperture.reshape(n, STEP, length).mean(axis=1, dtype=np.float32)
    signals -= float(black)
    signals *= float(255. / (white - black))
    active = np.flatnonzero((signals > 12.).sum(axis=0) >= 2)
    if len(active) < 50:
        return None
    start = max(0, int(active[0]) - 48)
    end = min(length, int(active[-1]) + 49)
    signals = np.ascontiguousarray(signals[:, start:end])
    smooth = cv2.GaussianBlur(signals, (5, 1), .65)
    sharp = cv2.GaussianBlur(signals, (3, 1), .42)
    prior = _slope_prior(aperture[:, start:end], 255. / (white - black))
    mapping = _station_map(smooth, prior)
    station_ids = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None], mapping.shape)

    def register(values):
        return cv2.remap(values, mapping, station_ids, cv2.INTER_LINEAR)

    aligned = register(sharp)
    # Saturated highlights are common on otherwise countable stacks. Only
    # reject an extended clipped area when even its local valleys have gone.
    # Use the sensor range as well as local contrast, since a dim sheet can
    # look white after the per-frame stretch above.
    glare_fraction = 0.
    if white >= .98 * np.iinfo(scan.dtype).max:
        levels = aligned.mean(axis=0, keepdims=True)
        window = np.ones((1, 11), np.uint8)
        high = cv2.dilate(levels, window)
        low = cv2.erode(levels, window)
        bright = high > 45.
        erased = (levels > 190.) & (high - low < 55.)
        glare_fraction = float(erased.sum() / max(1, bright.sum()))
        if bright.sum() >= 256 and glare_fraction > .5 and np.mean((aligned[:, bright[0]] > 245.)) > .4:
            empty = np.array([], dtype=int)
            return Profiles(start, stations, sharp, smooth, mapping, aligned, levels[0],
                            empty, empty, empty, 0., empty, glare_fraction, True)
    ridge, seam = _relief(sharp), _relief(-sharp)
    persistence = np.minimum(1., ridge / 24.) - np.minimum(1., seam / 24.)
    signal = register(sharp + .6 * (ridge - seam) + 40. * persistence).mean(axis=0)
    peaks, info = find_peaks(signal, distance=4, prominence=85., height=65.)
    if len(peaks) < 12:
        return None
    strength = aligned[:, peaks]
    # A dim but well separated outer sheet can be weaker than the body.
    # A glare crossing only a small part of the aperture cannot be a sheet.
    coverage = (strength > 28.).mean(axis=0)
    visible = (strength.mean(axis=0) > 83.) | (register(np.minimum(1., ridge / 24.))[:, peaks].mean(axis=0) > .72)
    keep = visible & (coverage >= .45)
    peaks, coverage = peaks[keep], coverage[keep]
    prominence = info['prominences'][keep]
    if len(peaks) < 12:
        return None
    pitch = float(np.median(np.diff(peaks)))
    if not 5. <= pitch <= 13. or np.median(prominence) < 190. or np.median(coverage) < .8:
        return None
    cuts = np.array([0, *(a + np.argmin(signal[a:b+1]) for a, b in zip(peaks, peaks[1:])), len(signal)-1])
    return Profiles(start, stations, sharp, smooth, mapping, aligned, signal, peaks, prominence,
                    cuts, pitch, coverage, glare_fraction)


@dataclass
class Sections:
    left: np.ndarray
    right: np.ndarray
    split: np.ndarray
    seam: np.ndarray
    widths: np.ndarray
    normal_widths: np.ndarray
    support: np.ndarray
    method: str = 'native_contact_sections'
    contact_score: np.ndarray | None = None


def measure_sections(p):
    """Measure native widths and resolve plausible contacts at most once."""
    # Only actual foreground contributes to thickness, never intervening air.
    indices = np.rint(p.mapping[:, p.peaks, None]).astype(np.int32) + np.arange(-13, 14, dtype=np.int32)
    station = np.arange(len(p.stations))[:, None, None]
    low = p.mapping[:, p.cuts[:-1], None]
    high = p.mapping[:, p.cuts[1:], None]
    centers = indices.astype(np.float32)
    inside = np.clip(np.minimum(centers - low, high - centers) + .5, 0., 1.)
    samples = np.clip(indices, 0, len(p.signal)-1)
    local = p.smooth[station, samples]
    # Use soft occupancy at three levels. A dark printed edge can be much
    # narrower at the bright core than at its base.
    widths = np.column_stack([
        (np.clip((local - level) / 45. + .5, 0., 1.) * inside).sum(axis=2).mean(axis=0)
        for level in (35., 75., 135.)
    ])
    typical = np.median(widths, axis=0)
    if typical[-1] < 1.5 or typical[0] > 1.3 * p.pitch:
        return None
    footprint, midtone, core = (widths / typical).T

    # Only wide bodies can be contacts. Keep the more expensive valley
    # search local to these candidates.
    candidates = np.flatnonzero(footprint > 1.05)
    indices = indices[:, candidates]
    low, high = low[:, candidates], high[:, candidates]
    # Each valley needs bright flanks at least two pixels away, both inside
    # this section. Cap each station's vote so a scratch cannot dominate.
    sharp = p.sharp[station, samples[:, candidates]]
    interior = np.where((indices >= low + 1) & (indices <= high - 1), sharp, 0.)
    before = np.maximum.accumulate(interior, axis=2)[:, :, :-4]
    after = np.maximum.accumulate(interior[:, :, ::-1], axis=2)[:, :, ::-1][:, :, 4:]
    flank = np.minimum(before, after)
    depth = np.maximum(0., flank - sharp[:, :, 2:-2])
    weak = np.minimum(1., depth / 24.) * np.clip((flank - 25.) / 50., 0., 1.)
    deep = np.minimum(1., depth / 110.) * np.clip((flank - 100.) / 90., 0., 1.)
    support = np.zeros_like(footprint)
    contrast = np.zeros_like(footprint)
    support[candidates] = weak.max(axis=2).mean(axis=0)
    contrast[candidates] = deep.max(axis=2).mean(axis=0)

    # Permit a dim ridge visible in many stations, or a deeper seam in a
    # few stations on a wider face. Mark subdivisions as estimates.
    # Interpolation can soften a dark line substantially while preserving its
    # extent. Combine depth and spatial support instead of testing depth alone.
    broad = (footprint > 1.15) & ((midtone > 1.27) | (footprint > 1.37))
    partial = broad & (contrast > .04) & ((support + contrast) / 2 > .10)
    thick = (footprint > 1.4) & (((midtone > 1.35) & (support > .015)) | (support > .22))
    profile = p.aligned.mean(axis=0)
    # Soft saturation avoids flipping the decision when a pixel crosses
    # a single gray level between two exposures.
    saturation = np.clip((profile - 225.) / 25., 0., 1.)
    clipped = np.diff(np.r_[0, np.cumsum(saturation, dtype=float)][p.cuts])
    # An almost fully saturated face often has a shallow, intermittent
    # central notch. Require a persistent seam to split such a plateau.
    # When a body is at least two bright cores wide, a real intermittent
    # shadow may still divide it despite clipping of the surrounding paper.
    glare = (clipped > .68 * widths[:, 2]) & (support < .4) & (core < 2.)

    # Keep unobserved gaps outside the exclusive box edges.
    axis = np.arange(len(profile))
    dark = profile < min(40., .35 * np.median(profile[p.peaks]))
    dark[p.peaks] = False
    previous = np.maximum.accumulate(np.where(dark, axis, -1))
    following = np.minimum.accumulate(np.where(dark, axis, len(profile))[::-1])[::-1]
    left = np.maximum(p.cuts[:-1] + .5, previous[p.peaks] + 1.)
    right = np.minimum(p.cuts[1:] + .5, following[p.peaks])
    occupied = right - left
    # A weak core diminishes both flanks, but a faint reflection beside
    # one thin sheet can do the same. Ease out the dim-core allowance
    # when both the occupied span and the midtone body are undersized.
    # Blend over one pixel so small shifts do not toggle the allowance.
    compensation = np.clip(core ** 2, .72, 1.)
    thin = np.clip(typical[1] - widths[:, 1], 0., 1.) * np.clip(p.pitch - occupied, 0., 1.)
    compensation += thin * (1. - compensation)
    recurring = support > .34 * compensation
    split = (recurring | partial | thick) & ~glare
    # A reflection from an exposed face in front of the first paper has no
    # bounding gap on the outside. Do not divide it on a weak notch alone.
    split &= (np.diff(p.cuts) < 4 * p.pitch) | (contrast > .2) | (support > .45)
    split &= occupied >= 5.
    seam = .5 * (left + right)
    for k in np.flatnonzero(split[candidates]):
        j = candidates[k]
        votes = weak[:, k]
        weights = votes.max(axis=1)
        rows = indices[:, k, 2:-2]
        observed = (votes * rows).sum(axis=1) / np.maximum(votes.sum(axis=1), 1e-6)
        measured = [np.interp(y, line, axis) for y, line in zip(observed, p.mapping)]
        middle = float(np.average(measured, weights=weights)) + .5
        seam[j] = np.clip(middle, left[j] + 2., right[j] - 2.)
    return Sections(left, right, split, seam, widths, typical, support)
