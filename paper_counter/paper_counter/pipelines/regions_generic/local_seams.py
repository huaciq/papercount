"""Trace short pieces of one shadow along a locally rectified paper edge."""
from __future__ import annotations

import numpy as np


def _runs(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return changes.reshape(-1, 2)


def trace_seam(gray, top, bottom, center, pitch, valid=None):
    """Find separate patches of darkness between two bright faces.

    All three curves are exclusive-edge coordinates (y increases downwards).
    Sample actual pixel centers inside the proposed body, never its neighbors.
    The local map only predicts where to look; darkness is measured before
    sharpening or horizontal projection.
    """
    h, width = gray.shape
    if h < 5 or width < 16:
        return []
    center = np.broadcast_to(center, (width,))
    radius = min(h, max(4, int(np.ceil(.85 * pitch))))
    x = np.arange(width)
    y = np.floor(center).astype(int)[None, :] + np.arange(-radius, radius+1)[:, None]
    inside = (y >= 0) & (y < h) & (y+.5 >= top+.5) & (y+.5 <= bottom-.5)
    rows = np.clip(y, 0, h-1)
    if valid is not None:
        inside &= valid[rows, x]
    levels = gray[rows, x].astype(np.float32)
    visible = np.where(inside, levels, 0.)
    # A valid trough must have bright material on BOTH sides, in the
    # same section. A step, outer shadow or black inter-sheet gap fails.
    upper = np.maximum.accumulate(visible, axis=0)[:-2]
    lower = np.maximum.accumulate(visible[::-1], axis=0)[::-1][2:]
    flank = np.minimum(upper, lower)
    valley = levels[1:-1]
    depth = flank - valley
    delta = y[1:-1] + .5 - center
    search = np.minimum(.32 * (bottom-top), max(1.25, .68 * pitch))
    usable = (inside[1:-1] & (np.abs(delta) <= search) &
              (flank >= 65.) & (depth >= np.maximum(22., .18 * flank)) &
              (valley <= levels[:-2]) & (valley <= levels[2:]))
    best = np.argmax(np.where(usable, depth, -1.), axis=0)
    present = usable[best, x]
    min_length = max(4, int(np.ceil(width * .016)))
    if np.count_nonzero(present) < min_length:
        return []
    offset = delta[best, x]
    contrast = depth[best, x]
    runs = []
    # Bridge a single lost column, not a run of saturated pixels.
    mask = present.copy()
    mask[1:-1] |= present[2:] & present[:-2]
    for start, stop in _runs(mask):
        idx = x[start:stop][present[start:stop]]
        if len(idx) < min_length:
            continue
        dy = np.median(offset[idx])
        # At half-pixel phase the two equal-depth central samples can
        # alternate across x; keep them in the same component.
        tol = max(1.1, .14 * pitch)
        good = idx[np.abs(offset[idx]-dy) <= tol]
        if len(good) < max(min_length, .7 * len(idx)):
            continue
        runs.append(dict(x0=int(start), x1=int(stop), columns=len(good),
                         offset_px=round(float(np.median(offset[good])), 3),
                         depth=round(float(np.median(contrast[good])), 1),
                         relative_depth=round(float(np.median(contrast[good] / flank[best[good], good])), 3)))
    return runs


def compare_contact(span, pitch, fragments, *, offset=0., width_ratio=None, geometry=None):
    """Compare a broad face with a proposed pair. Smaller residual fits better.

    Use ratio errors so changing the optical scale does not change the test.
    One face can be thick. Two faces must also fit on either side of the cut.
    Size alone can save at most log(2) when splitting, less than the penalty
    for an unobserved boundary. Saturation has a separate geometric witness.
    """
    z = float(span)/max(float(pitch), 1e-6)
    upper, lower = z/2 + offset/pitch, z/2 - offset/pitch

    def deviation(ratio):
        return abs(float(np.log(max(1e-6, ratio))))

    single = deviation(z)
    pair = .5*(deviation(upper)+deviation(lower))
    if width_ratio is not None:
        single = .5*(single+deviation(width_ratio))
        pair = .5*(pair+deviation(width_ratio/2))
    selected = [r['relative_depth'] for r in fragments if r.get('selected')]
    support = min(1., min(selected)/.5) if len(selected) >= 2 else 0.
    if geometry and geometry['accepted']:
        support = geometry['agreeing']/geometry['stations']
    single += support
    pair += 1.-support
    return dict(single_cost=single, pair_cost=pair, seam_evidence=support,
                span_in_pitches=z, prefer_pair=bool(pair < single))


def matching_fragments(runs, width, pitch):
    """Select and mark two independently visible pieces on a common layer.

    The intervening bright material can be arbitrarily long. Do not count
    adjacent fragments of one blemish, or two notches at different heights.
    """
    strong = [r for r in runs if r['depth'] >= 38 and r['relative_depth'] >= .24]
    pairs = []
    for i, first in enumerate(strong):
        for second in strong[i+1:]:
            separation = .5 * (second['x0'] + second['x1'] - first['x0'] - first['x1'])
            if separation < .12 * width or second['x0']-first['x1'] < 3:
                continue
            tolerance = min(max(1., .23*pitch), .75 + .025*separation)
            if abs(first['offset_px']-second['offset_px']) > tolerance:
                continue
            if first['columns']+second['columns'] < max(9, .04*width):
                continue
            pairs.append((first, second))
    if not pairs:
        return None
    pair = max(pairs, key=lambda pair: sum(r['columns'] * r['depth'] for r in pair))
    for run in pair:
        run['selected'] = True
    # Equal weight per piece so the longest opening cannot pull the cut
    # towards an unrelated shadow on one side.
    return float(np.mean([r['offset_px'] for r in pair]))
