"""Local single-image checks for contacts hidden in the horizontal average."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .local_seams import compare_contact, matching_fragments, trace_seam
from .native_profiles import Profiles, Sections
from ...preprocessing import to_gray


def _curve(mapping, cut):
    """Aligned edge -> y at every native column of the detection strip."""
    row = np.clip(cut-.5, 0, len(mapping)-1)
    i = int(row)
    return mapping[i]+.5+(row-i)*(mapping[min(i+1, len(mapping)-1)]-mapping[i])


def _clipped_spacing(p: Profiles, s: Sections, candidate):
    """Check the extra pitch on both sides at independent native stations.

    This is only a geometric estimate. No pixel in a blown-out white plateau
    is evidence of an internal boundary. Require an excess in integrated
    material as well as spacing; wide empty spaces do not count as material.
    """
    idx = np.arange(candidate-8, candidate+9)
    station = np.arange(len(p.stations))[:, None, None]
    x = np.rint(p.mapping[:, p.peaks[idx], None]).astype(int) + np.arange(-11, 12)
    x = x.clip(0, len(p.signal)-1)

    def native(cuts):
        edge = cuts[idx]
        lo = np.floor(edge).astype(int).clip(0, len(p.signal)-2)
        return p.mapping[:, lo] + (p.mapping[:, lo+1]-p.mapping[:, lo])*(edge-lo)

    inside = (x+.5 >= native(s.left)[:, :, None]) & (x+.5 <= native(s.right)[:, :, None])
    levels = np.where(inside, p.sharp[station, x], 0.)
    mass = levels.sum(axis=2)
    centers = (levels*x).sum(axis=2) / np.maximum(mass, 1.)
    # Leave the suspect body and its two spacings out of their references.
    gaps = np.diff(centers, axis=1)
    period = np.median(np.delete(gaps, [7, 8], axis=1), axis=1)
    ratios = gaps[:, 7:9] / np.maximum(period[:, None], 1.)
    span = ratios.sum(axis=1)
    volume = mass[:, 8] / np.maximum(1., np.median(np.delete(mass, 8, axis=1), axis=1))
    # A fraction-of-a-pixel shift transfers some of the clipped crest
    # into its shoulders. Count soft occupancy instead of whole pixels.
    white = np.clip((levels[:, 8]-190.)/45., 0., 1.)
    plateau = (levels[:, 8].max(axis=1) > 238.) & (white.sum(axis=1) >= 2.5)
    missing = ((ratios.min(axis=1) >= 1.09) & (ratios.max(axis=1) < 2.) &
               (span >= 2.5) & (span <= 3.55) & (np.abs(period-p.pitch) <= .25*p.pitch))
    agree = missing & plateau & (volume > 1.12)
    # One uniformly thick sheet can also occupy two pitches. Without
    # variation in its exposed area, a geometric split is too ambiguous.
    variation = mass[:, 8].std() / max(1., mass[:, 8].mean())
    accepted = (agree.mean() >= 2./3. and plateau.mean() >= .85 and .04 <= variation <= .16
                and np.median(span) >= 2.6 and np.median(volume) >= 1.25)
    return dict(accepted=bool(accepted), stations=int(len(agree)), agreeing=int(agree.sum()),
                span_ratio=float(np.median(span)), area_ratio=float(np.median(volume)),
                area_variation=float(variation), plateau_fraction=float(plateau.mean()))


def review_contacts(image, mapping, p: Profiles, s: Sections):
    """Review wide bodies only. Output evidence uses the displayed strip's x axis."""
    h, width = mapping.shape
    gray = to_gray(image)
    if gray.dtype != np.uint8:
        gray = gray.astype(np.float32) * (255. / np.iinfo(gray.dtype).max)
    reference = median_filter(s.widths[:, 1], size=15, mode='reflect')
    ratio = s.widths[:, 1] / np.maximum(.1, reference)
    spans = s.right-s.left
    check = s.split | ((ratio >= 1.3) & (spans >= .95*p.pitch) & (spans <= 3*p.pitch))
    if not np.any(check):
        return {}
    dense = s.contact_score is not None
    # Dark-field scans can lose valleys to sensor clipping. Brightening a
    # low-exposure image digitally is not evidence of saturated source data.
    clipped = dense and np.mean(gray >= 245.) > .1
    reviewed = {}
    original = s.split.copy()
    for j in np.flatnonzero(check):
        upper, lower = h-s.right[j], h-s.left[j]
        middle = .5*(upper+lower)
        runs = trace_seam(gray, _curve(mapping, upper), _curve(mapping, lower),
                          _curve(mapping, middle), p.pitch)
        offset = matching_fragments(runs, width, p.pitch)
        detail = dict(width_ratio=float(ratio[j]), fragments=runs,
                      coherent_pair=offset is not None, measured_columns=sum(r['columns'] for r in runs))
        detail['comparison'] = compare_contact(spans[j], p.pitch, runs, offset=offset or 0.,
                                               width_ratio=ratio[j])
        # A single short deep scratch can tip a nine-row average. Insist
        # on agreement when such marks are the only evidence for a cut.
        isolated = (runs and offset is None and ratio[j] >= 1.4
                    and s.support[j] < .16 and detail['measured_columns'] <= .10*width
                    and max(r['depth'] for r in runs) >= 80.)
        # Noise on a featureless plateau can barely exceed the old
        # thickness gate even when it contains no visible shadow.
        weak_plateau = (not dense and not runs and s.support[j] < .04
                        and ratio[j] > 1.4 and s.split[j])
        if (isolated or weak_plateau) and s.split[j]:
            s.split[j] = False
            detail['decision'] = 'isolated_mark'
        if offset is not None and spans[j] >= max(5., .95*p.pitch):
            target = h-(middle+offset)
            if s.split[j] and abs(s.seam[j]-target) <= max(1., .2*p.pitch):
                detail['decision'] = 'confirmed_fragments'
            elif (not s.split[j] and detail['comparison']['prefer_pair']
                  and ratio[j] >= 1.4 and 1.1*p.pitch <= spans[j] <= 2.8*p.pitch
                  and not np.any(original[max(0,j-1):j+2])):
                s.split[j] = True
                s.seam[j] = np.clip(target, s.left[j]+2., s.right[j]-2.)
                detail['decision'] = 'aligned_fragments'
        if (clipped and not s.split[j] and not runs and 8 <= j < len(s.split)-8
                and ratio[j] >= 1.3 and spans[j] >= max(5., p.pitch)
                and not np.any(original[j-1:j+2])):
            geometry = _clipped_spacing(p, s, j)
            detail['geometry'] = geometry
            detail['comparison'] = compare_contact(spans[j], p.pitch, runs, width_ratio=ratio[j],
                                                   geometry=geometry)
            if geometry['accepted'] and detail['comparison']['prefer_pair']:
                s.split[j] = True
                s.seam[j] = .5*(s.left[j]+s.right[j])
                detail['decision'] = 'clipped_spacing_estimate'
        if 'decision' not in detail:
            detail['decision'] = ('profile_split' if s.split[j] else 'keep_single')
        reviewed[int(j)] = detail
    return reviewed
