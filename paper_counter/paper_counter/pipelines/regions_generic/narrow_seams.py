"""Recover a compressed pair when the original gray levels show a seam."""
from __future__ import annotations

import math

import numpy as np

from .local_seams import compare_contact, matching_fragments, trace_seam


def _observe_seam(raw, valid, observation, top, bottom, pitch, *, faces=None, supporting_strips=None):
    middle = (top + bottom) / 2 if faces is None else (faces[0] + faces[1]) / 2
    near, far = max(1, round(.14 * pitch)), max(2, round(.30 * pitch))
    # Adjacent strips can retain a small residual slope after tangent alignment.
    if faces is None:
        first, last = top + .44 * pitch, bottom - .44 * pitch
    else:
        first, last = faces[0] + 1, faces[1] - 1
    lower = math.ceil(max(top + far, first, middle - .25 * pitch))
    upper = math.floor(min(bottom - far - 1, last, middle + .25 * pitch))
    rows = np.arange(lower, upper + 1)
    if not len(rows):
        return []

    bounds = (max(0, round(top - 2 * pitch)), min(len(raw), round(bottom + 2 * pitch)))
    offsets = np.arange(near, far + 1)
    before, after = rows[:, None] - offsets, rows[:, None] + offsets
    votes = []
    for strip, (left, right) in enumerate(observation['bounds']):
        if supporting_strips is not None and strip not in supporting_strips:
            continue
        signal = observation['raw_signals'][strip]
        low, high = np.percentile(signal[bounds[0]:bounds[1]], [10, 90])
        threshold = max(2., .035 * (high - low))
        upper_face = before[np.arange(len(rows)), np.argmax(signal[before], axis=1)]
        lower_face = after[np.arange(len(rows)), np.argmax(signal[after], axis=1)]
        depth = np.minimum(signal[upper_face], signal[lower_face]) - signal[rows]
        local_minimum = (signal[rows] <= signal[rows - 1]) & (signal[rows] <= signal[rows + 1])
        supported = np.flatnonzero(local_minimum & (depth >= threshold)
                                   & (observation['weights'][strip, rows] >= .15))
        for index in supported[np.argsort(-depth[supported])]:
            seam, above, below = rows[index], upper_face[index], lower_face[index]
            columns = slice(left, right)
            raw_depth = np.minimum(raw[above, columns], raw[below, columns]) - raw[seam, columns]
            seen = valid[seam, columns] & valid[above, columns] & valid[below, columns]
            coverage = float(np.mean(seen & (raw_depth >= .65 * threshold)))
            if coverage >= .45:
                votes.append(dict(strip=strip, row=int(seam), gray_depth=float(depth[index]),
                                  column_support=coverage))
                break
    tolerance = max(1, round(.12 * pitch))
    matches = [[b for b in votes if abs(a['row'] - b['row']) <= tolerance] for a in votes]
    agreement = max(matches, key=len, default=[])
    return agreement if len(agreement) >= 2 else []


def _compressed_pair(unit, bands, pitch, above, below):
    """Check two observed faces against their immediate neighbors."""
    members = sorted((bands[i] for i in unit['band_ids']), key=lambda band: band['center'])
    if not 2 <= len(members) <= 3:
        return None
    gap = np.diff([b['center'] for b in members])
    split = 1 + int(np.argmax(gap))
    faces, observed_strips = [], []
    for group in (members[:split], members[split:]):
        # Residual slope can leave separate proposals for one ridge. Combine
        # them only when each strip saw one peak and their row ranges agree.
        support = [s for band in group for s in band.get('source_strips', ())]
        unique_strips = set(support)
        if (len(unique_strips) < 2 or len(unique_strips) != len(support)
                or group[-1]['center'] - group[0]['center'] > .4 * pitch):
            return None
        faces.append(sum(b['center'] * len(b['source_strips']) for b in group) / len(support))
        observed_strips.append(unique_strips)
    first, second = faces
    shared_strips = observed_strips[0] & observed_strips[1]
    if (len(shared_strips) >= 2 and .55 * pitch <= second - first <= 1.25 * pitch
            and .48 * pitch <= first - above <= 1.9 * pitch
            and .48 * pitch <= below - second <= 1.9 * pitch
            and 2.2 * pitch <= below - above <= 3.55 * pitch):
        return (first, second), shared_strips
    return None


def _adjacent_face_center(unit, bands):
    if len(unit['band_ids']) == 1:
        band = bands[unit['band_ids'][0]]
        if len(band.get('source_strips', ())) >= 2:
            return band['center']
    return (unit['top'] + unit['bottom']) / 2


def split_narrow_seams(units, bands, observation, local_period, *, raw, valid, peaks_per_body=1):
    """Look inside a merged body only where neighboring layers leave room for two."""
    centers = np.array([(u['top'] + u['bottom']) / 2 for u in units])
    pitches = local_period[np.minimum(len(local_period) - 1, centers.astype(int))]
    gaps = np.diff(centers)
    if len(gaps) < 4:
        return units, []
    previous, above, below, following = gaps[:-3], gaps[1:-2], gaps[2:-1], gaps[3:]
    pitch = pitches[2:-2]
    regular = ((.65 * pitch <= previous) & (previous <= 1.35 * pitch)
               & (.65 * pitch <= following) & (following <= 1.35 * pitch))
    missing_slot = ((1.18 * pitch <= np.minimum(above, below))
                    & (np.maximum(above, below) <= 1.95 * pitch)
                    & (2.5 * pitch <= above + below) & (above + below <= 3.55 * pitch))
    candidates = set((2 + np.flatnonzero(regular & missing_slot)).tolist())
    repaired, splits = [], []
    for index, unit in enumerate(units):
        top, bottom, pitch = unit['top'], unit['bottom'], float(pitches[index])
        if not 1.08 * pitch <= bottom - top <= 2.20 * pitch:
            repaired.append(unit)
            continue
        # A cut can move the geometric center of a body. Look for a seam in
        # the strips that independently observed both ridges.
        faces, supporting_strips = None, None
        if peaks_per_body == 1 and 1 < index < len(units) - 2:
            pair = _compressed_pair(unit, bands, pitch, _adjacent_face_center(units[index - 1], bands),
                                    _adjacent_face_center(units[index + 1], bands))
            if pair is not None:
                faces, supporting_strips = pair
        if faces is None and index not in candidates:
            repaired.append(unit)
            continue
        independent_centers = faces
        if faces is None and gaps[index - 1] + gaps[index] < 2.62 * pitch:
            # Compressed spacing by itself is ambiguous. Here two native
            # faces must also have been observed across multiple strips.
            independent_centers = sorted(bands[i]['center'] for i in unit['band_ids']
                                         if len(bands[i].get('source_strips', ())) >= 2)
            if len(independent_centers) != 2 or independent_centers[1] - independent_centers[0] < .32 * pitch:
                repaired.append(unit)
                continue
        agreement = _observe_seam(raw, valid, observation, top, bottom, pitch,
                                  faces=faces, supporting_strips=supporting_strips)
        fragments = []
        if agreement:
            cut = float(np.median([vote['row'] for vote in agreement])) + .5
        elif (index in candidates and peaks_per_body == 1 and bottom-top >= 1.4*pitch
              and not unit.get('partial') and len(unit['band_ids']) == 1):
            # A pair of small openings can both fall in the same third
            # of a wide image. Check the individual aligned columns.
            middle = .5*(top+bottom)
            fragments = trace_seam(raw, top, bottom, middle, pitch, valid)
            offset = matching_fragments(fragments, raw.shape[1], pitch)
            # Close to an outside edge the two notches may simply belong
            # to the neighboring sheet. A split needs room for both faces.
            if (offset is None or abs(offset) > .25*pitch
                    or min(middle+offset-top, bottom-middle-offset) < .65*pitch
                    or sum(r['relative_depth'] >= .35 for r in fragments) < 2):
                repaired.append(unit)
                continue
            cut = middle+offset
            comparison = compare_contact(bottom-top, pitch, fragments, offset=offset)
            if not comparison['prefer_pair']:
                repaired.append(unit)
                continue
        else:
            repaired.append(unit)
            continue
        if independent_centers is not None and not independent_centers[0] < cut < independent_centers[1]:
            repaired.append(unit)
            continue
        detail = dict(source_unit=unit['id'], cut_row=cut, local_pitch_px=pitch,
                      source_span=[top, bottom], strip_evidence=agreement)
        if fragments:
            detail.update(fragments=fragments, decision='aligned_fragments', comparison=comparison)
        splits.append(detail)
        for side, start, stop in (('above', top, cut), ('below', cut, bottom)):
            members = [i for i in unit['band_ids'] if start <= bands[i]['center'] < stop]
            repaired.append(dict(unit, id=f"{unit['id']}_seam_{side}", top=start, bottom=stop,
                                 band_ids=members, thickness_inferred=bool(fragments) or unit['thickness_inferred'] or not members,
                                 evidence=dict(unit['evidence'], narrow_seam=dict(detail, side=side))))
    return repaired, splits
