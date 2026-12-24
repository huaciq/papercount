"""Resolve close edges at native resolution on dense or low-light scans."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .native_profiles import Profiles, Sections


def _ramp(values, lo, hi):
    return np.clip((values - lo) / (hi - lo), 0., 1.)


def _resolved_peaks(p: Profiles) -> Profiles:
    # The coarse pass establishes an optical period. At small periods the
    # minimum distance of four pixels can suppress a real neighboring crest.
    peaks, info = find_peaks(p.signal, prominence=22., height=20., distance=3)
    strength = p.aligned[:, peaks]
    coverage = (strength > 16.).mean(axis=0)
    prominence = info['prominences']
    level = strength.mean(axis=0)
    keep = (coverage > .42) & (prominence >= 45.) & (p.signal[peaks] >= 26.) & (
        (level > 50.) | (prominence > 86.) | ((coverage > .62) & (prominence > 49.)))
    # A detached end sheet can be in shadow. Require a narrow crest between
    # dark flanks so a dim printed patch on the exposed face does not qualify.
    if keep.any():
        outer = (peaks < peaks[keep][0] - p.pitch) | (peaks > peaks[keep][-1] + p.pitch)
        profile = p.aligned.mean(axis=0)
        flank = np.maximum(profile[np.maximum(0, peaks-4)], profile[np.minimum(len(profile)-1, peaks+4)])
        faint_coverage = (strength > 6.).mean(axis=0)
        faint = outer & (level > 7.) & (flank < .35 * level) & (faint_coverage > .48)
        coverage[faint] = faint_coverage[faint]
        keep |= faint
    peaks = peaks[keep]
    if len(peaks) < 12:
        return p
    cuts = np.array([0, *(a + np.argmin(p.signal[a:b+1]) for a, b in zip(peaks, peaks[1:])),
                     len(p.signal)-1])
    return replace(p, peaks=peaks, cuts=cuts, prominence=info['prominences'][keep],
                   coverage=coverage[keep])


def _local_ratio(width):
    reference = median_filter(width, size=15, mode='reflect')
    return width / np.maximum(reference, .1)


def _shadow(face, mask):
    """Measure the valley below the weaker of its two bounding shoulders."""
    inside = face * mask
    before = np.maximum.accumulate(inside, axis=2)[:, :, :-4]
    after = np.maximum.accumulate(inside[:, :, ::-1], axis=2)[:, :, ::-1][:, :, 4:]
    flank = np.minimum(before, after)
    return np.maximum(0., flank - face[:, :, 2:-2]), flank


def _contact_evidence(p: Profiles):
    # Work in the original station coordinates. Warping the whole strip
    # first would broaden a tilted single edge and can erase a narrow valley.
    x = np.rint(p.mapping[:, p.peaks, None]) + np.arange(-12, 13, dtype=np.float32)
    # Estimate each minimum between pixel centers before measuring width.
    # A one-pixel jump on a six-pixel pitch can otherwise change the decision.
    cuts = p.cuts[1:-1]
    a, b, d = p.signal[cuts-1], p.signal[cuts], p.signal[cuts+1]
    delta = np.r_[0., .5*(a-d)/(a+d-2*b+1e-4), 0.].astype(np.float32)
    mapped = p.mapping[:, p.cuts]
    neighbor = p.mapping[:, p.cuts + np.sign(delta).astype(int)]
    projected = mapped + np.abs(delta) * (neighbor - mapped)
    left = projected[:, :-1, None]
    right = projected[:, 1:, None]
    weight = np.clip(np.minimum(x-left, right-x) + .5, 0., 1.)
    idx = np.clip(x.astype(np.int32), 0, len(p.signal)-1)
    station = np.arange(len(p.stations))[:, None, None]
    values = p.sharp[station, idx]
    peak = np.where(weight > .45, values, 0.).max(axis=2, keepdims=True)
    floor = (values + np.maximum(.91-weight, 0.) * 105.).min(axis=2, keepdims=True)
    floor = np.minimum(floor, .5 * peak)
    amplitude = peak - floor
    relative = np.clip((values - floor) / np.maximum(12., amplitude), 0., 1.)

    def width_at(signal):
        return (weight * signal).sum(axis=2).mean(axis=0)

    widths = np.column_stack([
        width_at(_ramp(relative, .10, .30)),
        width_at(relative),
        width_at(_ramp(relative, .375, .625)),
    ])
    # The optical spread distinguishes a shoulder from a wider empty gap.
    mass = weight * np.maximum(0., relative - .08)
    mass /= np.maximum(mass.sum(axis=2, keepdims=True), .1)
    center = (mass * x).sum(axis=2, keepdims=True)
    spread = np.sqrt((mass * (x-center)**2).sum(axis=2)).mean(axis=0)
    base = _local_ratio(widths[:, 1])
    core = _local_ratio(widths[:, 2])
    radius = _local_ratio(spread)
    extent = .35 * base + .20 * core + .45 * np.minimum(radius, 2.)

    # Check the raw shadow and its response to a one-pixel unsharp mask.
    # A single scratch has limited weight even if it is very dark.
    mask = _ramp(weight, .35, 1.)
    depth, flank = _shadow(relative, mask)
    direct = _ramp(depth, 0., .14) * _ramp(flank, .08, .31)
    detail = p.sharp - cv2.GaussianBlur(p.sharp, (7, 1), 1.)
    enhanced = np.maximum(0., relative + 3.5 * detail[station, idx] / np.maximum(18., amplitude))
    depth, flank = _shadow(enhanced, mask)
    deep = _ramp(depth, 0., .25) * _ramp(flank, .26, .78)
    faint = _ramp(depth, 0., .30) * _ramp(flank, .12, .39)
    support = direct.max(axis=2).mean(axis=0)
    joint = (support + deep.max(axis=2).mean(axis=0) + faint.max(axis=2).mean(axis=0)) / 3.
    score = _ramp(extent + .55*joint, 1.24, 1.67) * _ramp(joint, .025, .24)
    score = np.maximum(score, _ramp(support, .18, .50) * _ramp(radius, 1.12, 1.46))

    # Under low light look for a consistent offset of the bright core from
    # the whole body, or a persistent notch. A wide, symmetric face alone
    # is insufficient. Offset is signed so noise on opposite sides cancels.
    dim = 1. - _ramp(np.median(peak.mean(axis=0)), 156., 190.)
    high = weight * _ramp(relative, .66, .98)
    core_center = (high*x).sum(axis=2) / np.maximum(high.sum(axis=2), 1e-5)
    offset = np.abs(np.clip(center[:, :, 0]-core_center, -1., 1.).mean(axis=0))
    shoulder = dim * _ramp(extent, 1.05, 1.25) * _ramp(base, 1.02, 1.18) * _ramp(radius, 1.06, 1.26)
    shoulder *= 1. - _ramp(peak[:, :, 0].mean(axis=0), 185., 225.)
    shoulder *= np.maximum(_ramp(joint, .01, .10), _ramp(offset, .04, .22))
    spans = np.diff(p.cuts) / p.pitch
    bounded = np.maximum(_ramp(5.-spans, 0., 1.), _ramp(support, .25, .50))

    # Sharpening raises both rims of a single white face. Check the original
    # level at each proposed valley. A real notch can be visible at just a
    # few stations. Reject false votes before adding low-light evidence or
    # summing across the frame, so they cannot trigger a split elsewhere.
    suspect = (score > 0.) & (support < .08)
    if suspect.any():
        votes = deep[:, suspect] + faint[:, suspect]
        white = _ramp(values[:, suspect, 2:-2], 225., 240.)
        plateau = (votes * white).max(axis=2).mean(axis=0)
        visible = (votes * (1. - white)).max(axis=2).mean(axis=0)
        evidence = _ramp(visible + support[suspect], .01, .08)
        score[suspect] *= 1. - _ramp(plateau, .20, .50) * (1. - evidence)

    score = np.maximum(score, shoulder) * _ramp(spans, .8, 1.02) * bounded
    # For very broad, symmetric faces insist on a shadow before sharpening.
    raw_evidence = np.maximum(_ramp(support, .015, .08), _ramp(offset, .04, .12))
    score *= np.maximum(raw_evidence, 1. - _ramp(extent, 1.50, 1.85))
    return widths, support, score, direct + deep + faint, x[:, :, 2:-2]


def resolve_contacts(p: Profiles):
    """Use soft contact evidence to place complete, nonoverlapping sections."""
    p = _resolved_peaks(p)
    widths, support, score, votes, rows = _contact_evidence(p)
    profile = p.aligned.mean(axis=0)
    # Trim blank background on both sides even when a detached layer is far
    # from the stack. Only the occupied span can be subdivided.
    axis = np.arange(len(profile))
    dark = profile < min(18., .12 * np.median(profile[p.peaks]))
    dark[p.peaks] = False
    previous = np.maximum.accumulate(np.where(dark, axis, -1))
    following = np.minimum.accumulate(np.where(dark, axis, len(profile))[::-1])[::-1]
    left = np.maximum(p.cuts[:-1] + .5, previous[p.peaks] + 1.)
    right = np.minimum(p.cuts[1:] + .5, following[p.peaks])
    score[right-left < 4.] = 0.

    # In well exposed scans unrelated faint responses must not push a
    # marginal body across a frame-wide rounding boundary. Preserve the
    # calibrated aggregate shoulder model for low-light scans only.
    dim = np.median(profile[p.peaks]) < 156.
    split = score >= .5
    if dim:
        candidates = np.flatnonzero(score >= .25)
        count = min(len(candidates), int(np.rint(score.sum())))
        order = np.argsort(-score[candidates], kind='stable')
        split[:] = False
        split[candidates[order[:count]]] = True
    seam = .5 * (left + right)
    for j in np.flatnonzero(split):
        v = votes[:, j]
        weights = v.max(axis=1)
        if weights.sum() < .1 * len(weights):
            continue
        y = (v * rows[:, j]).sum(axis=1) / np.maximum(v.sum(axis=1), 1e-6)
        aligned = [np.interp(value, line, axis) for value, line in zip(y, p.mapping)]
        measured = float(np.average(aligned, weights=weights)) + .5
        seam[j] = np.clip(measured, left[j]+2., right[j]-2.)
    return p, Sections(left, right, split, seam, widths, np.median(widths, axis=0), support,
                       method='local_contact_evidence', contact_score=score)
