"""Confirm weak local bands without changing the selected detection strip."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .observations import observe
from .strip_structure import eligible_for_recovery


def band_overlap(left, right):
    intersection = min(left['bottom'], right['bottom'])-max(left['top'], right['top'])
    union = max(left['bottom'], right['bottom'])-min(left['top'], right['top'])
    return max(0, intersection)/union


def wide_single_wall_gaps(cores, parameters):
    if parameters.grouping.flute_layers_per_board != 1 or len(cores) < 4:
        return []
    typical_spacing = np.median(np.diff([band['center'] for band in cores]))
    return [(above,below) for above,below in zip(cores,cores[1:])
            if below['center']-above['center'] >= 1.6*typical_spacing
            and below['top']-above['bottom'] >= 2*parameters.observation.minimum_band_height]


def band_witness(left, width, band, overlap):
    return dict(x1=left, x2=left+width, band=[band['top'],band['bottom']],
                overlap=overlap, repetition_score=band['repetition_score'])


def corroborate_liner_corridor(above, below, probes, arrays, start, width, parameters):
    """Find a separate observed wave between the same two neighbors in other strips."""
    witnesses = []
    for left, bands in probes:
        if len(bands) < 3:
            continue
        a = max(range(len(bands)), key=lambda i:band_overlap(above,bands[i]))
        b = max(range(len(bands)), key=lambda i:band_overlap(below,bands[i]))
        if b-a != 2 or min(band_overlap(above,bands[a]),band_overlap(below,bands[b])) < .42:
            continue
        candidate = bands[a+1]
        if not (above['bottom'] <= candidate['top'] < candidate['bottom'] <= below['top']):
            continue
        witnesses.append((left,candidate))
    if len(witnesses) < 2:
        return None
    representative = max((band for _,band in witnesses), key=lambda b:b['repetition_score'])
    agreement = [(left,band) for left,band in witnesses if band_overlap(band,representative) >= .55]
    if len(agreement) < 2:
        return None
    positions = [left for left,_ in agreement]
    if max(positions)-min(positions) < .2*width or max(abs(left-start) for left in positions) < .45*width:
        return None
    a = int(round(np.median([band['top'] for _,band in agreement])))
    b = int(round(np.median([band['bottom'] for _,band in agreement])))
    liner = arrays['shaded_liner_profile']
    upper = float(np.max(liner[above['bottom']:a+2], initial=0.))
    lower = float(np.max(liner[b-2:below['top']], initial=0.))
    strength = float(arrays['activity'][a:b].mean())
    local_peak = float(np.max(arrays['profile'][a:b], initial=0.))
    if (min(upper,lower) < .72 or local_peak < parameters.observation.low_threshold
            or strength < max(.0018,.25*parameters.observation.minimum_mean_wave_activity)):
        return None
    proof = dict(method='liner_corridor', local_strength=strength, local_peak=local_peak,
                 liner_support=[upper,lower],
                 witnesses=[band_witness(left,width,band,band_overlap(band,representative)) for left,band in agreement])
    return dict(representative, top=a, bottom=b, center=float(np.median([band['center'] for _,band in agreement])),
                height=b-a, score=.65*representative['score'], recovery=proof)


def recover_neighbor_waves(cores, quality, arrays, stack, valid, geometry, parameters):
    rejected = quality['rejected_bands']
    floor = parameters.observation.minimum_mean_wave_activity
    weak = [band for band in rejected if eligible_for_recovery(band,floor)]
    gaps = wide_single_wall_gaps(cores,parameters)
    selection = geometry.get('strip_selection')
    if not (weak or gaps) or not selection or not selection['applied']:
        return cores
    start, stop = selection['selected_x1'], selection['selected_x2']
    width = stop-start
    step = max(1, width//4)
    last = stack.shape[1]-width
    starts = sorted({min(last, max(0, start+offset*step)) for offset in (-4,-3,-2,-1,1,2,3,4)})
    starts = [left for left in starts if abs(left-start) >= step*.85]
    candidates = [*cores, *weak]
    supporting = [[] for _ in weak]
    # Include both flanking cores. For a valid witness the best overlap
    # with either flank is positive, so removing bands entirely outside
    # this span preserves the best matches and the distance between them.
    targets = weak + [flank for gap in gaps for flank in gap]
    probe_rows = min(b['top'] for b in targets), max(b['bottom'] for b in targets)

    def probe(left):
        verified, _, _ = observe(stack[:,left:left+width], valid[:,left:left+width],
                                 parameters.preparation, parameters.observation, geometry, probe_rows=probe_rows)
        return left, verified

    # Independent read-only strips. Preserve x order for witness ties and
    # limit concurrent float buffers on very tall stacks.
    workers = min(4, cv2.getNumThreads(), len(starts), 2_000_000//(width*len(stack)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            probes = list(pool.map(probe, starts))
    else:
        probes = [probe(left) for left in starts]
    for left, verified in probes:
        if not weak:
            break
        per_candidate = {}
        for other in verified:
            index = max(range(len(candidates)), key=lambda i:band_overlap(candidates[i], other))
            if index < len(cores):
                continue
            matched = candidates[index]
            overlap = band_overlap(matched, other)
            if overlap < .45 or abs(matched['center']-other['center']) > .4*max(matched['height'],other['height']):
                continue
            evidence = band_witness(left,width,other,overlap)
            if index not in per_candidate or overlap > per_candidate[index]['overlap']:
                per_candidate[index] = evidence
        for index,evidence in per_candidate.items():
            supporting[index-len(cores)].append(evidence)
    recovered = []
    for band, witnesses in zip(weak,supporting):
        distinct = len({witness['x1'] for witness in witnesses}) >= 2
        strong = any(abs(witness['x1']-start) >= .4*width and witness['overlap'] >= .65
                     and witness['repetition_score'] >= .4 for witness in witnesses)
        if distinct or strong:
            recovered.append(dict(band, reasons=[], recovery=dict(method='weak_local_band', reasons=band['reasons'],
                                                                   witnesses=witnesses)))
    for above,below in gaps:
        if any(above['bottom'] <= band['center'] <= below['top'] for band in recovered):
            continue
        candidate = corroborate_liner_corridor(above,below,probes,arrays,start,width,parameters)
        if candidate is not None:
            recovered.append(candidate)
    recovered_spans = {(band['top'], band['bottom']) for band in recovered}
    quality['neighbor_probe_starts'] = starts
    quality['recovered_bands'] = recovered
    if not recovered:
        return cores
    quality['rejected_bands'] = [band for band in rejected if (band['top'],band['bottom']) not in recovered_spans]
    combined = sorted([*cores, *recovered], key=lambda band:band['center'])
    for i, band in enumerate(combined, 1):
        band['id'] = f'core:{i}'
    quality['core_count'] = len(combined)
    return combined


def mark_unresolved_gaps(cores, interfaces, quality, activity_floor):
    unresolved = [band for band in quality['rejected_bands'] if eligible_for_recovery(band,activity_floor)]
    for left, right, interface in zip(cores, cores[1:], interfaces):
        inside = [[band['top'],band['bottom']] for band in unresolved
                  if left['bottom'] <= band['top'] and band['bottom'] <= right['top']]
        if inside:
            interface['unresolved_wave_bands'] = inside
    quality['unresolved_wave_bands'] = [[band['top'],band['bottom']] for band in unresolved]
    return unresolved
