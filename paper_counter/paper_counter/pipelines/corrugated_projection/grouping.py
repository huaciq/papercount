"""Measured interface evidence and bounded sequence grouping, never count fitting."""
from __future__ import annotations

import math
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .observations import intervals


def _best_trough(filtered, valid, a, b, radius, minimum_contrast, best):
    """Score a whole contact corridor, retaining the earliest strict maximum."""
    mid = slice(a+radius, b-radius)
    lower = slice(a+2*radius, b)
    upper = slice(a, b-2*radius)
    flank = np.minimum(filtered[upper], filtered[lower])
    # A curved contact can drift a few rows between columns. Replication
    # limits the local maximum to this corridor, including its first/last row.
    tolerance = min(4, max(1, (b-a)//8))
    delta = cv2.dilate(flank-filtered[mid], np.ones((2*tolerance+1, 1), np.uint8),
                       borderType=cv2.BORDER_REPLICATE)
    support = valid[upper] & valid[mid] & valid[lower]
    counts = support.sum(axis=1)
    hits = support & (flank >= 35.) & (delta >= minimum_contrast)
    coverage = hits.sum(axis=1) / np.maximum(1, counts)
    # Contrast can only reduce coverage. Avoid sorting rows that cannot win.
    rows = np.flatnonzero(coverage > best['score'])
    if not rows.size:
        return best
    values = np.maximum(delta[rows], 0)
    if np.all(counts[rows] == values.shape[1]):
        contrast = np.median(values, axis=1)
    else:
        # Keep invalid border pixels out of the median, including both middle
        # values for rows with an even number of valid columns.
        values[~support[rows]] = np.nan
        contrast = np.nanmedian(values, axis=1)
    score = coverage[rows]*np.minimum(1., contrast.astype(float)/(2*minimum_contrast))
    winner = int(np.argmax(score))
    if score[winner] <= best['score']:
        return best
    row = rows[winner]
    return dict(score=float(score[winner]), y=float(a+radius+row), coverage=float(coverage[row]),
                contrast=float(contrast[winner]), radius=radius)


def measure_interfaces(cores, raw, valid, parameters):
    interfaces = []
    if len(cores) < 2:
        return interfaces
    # Flank comparisons stay between adjacent observed core envelopes. A
    # double response at the two edges of one bright liner is not a dark seam.
    filtered = gaussian_filter1d(raw, .65, axis=0)
    for index, (left, right) in enumerate(zip(cores, cores[1:])):
        a = max(0, int(math.ceil(left['center']+.18*left['height'])))
        b = min(len(raw), int(math.floor(right['center']-.18*right['height'])))
        if b <= a:
            a, b = int(left['center'])+1, int(right['center'])
        best = dict(score=0., y=(left['bottom']+right['top'])*.5, coverage=0., contrast=0., radius=0)
        if b-a >= 3:
            for radius in sorted(set([1, 2, 3, max(1, (b-a)//4)])):
                if 2*radius >= b-a:
                    continue
                best = _best_trough(filtered, valid, a, b, radius, parameters.minimum_seam_contrast, best)
        segment = raw[a:b]
        mask = valid[a:b]
        if len(segment):
            signal = (segment*mask).sum(axis=1)/np.maximum(mask.sum(axis=1), 1)
            low, high = float(np.min(signal)), float(np.max(signal))
            bright_rows = signal >= max(35., low+.5*(high-low))
            runs = intervals(bright_rows)
            liner_support = float(np.max(((segment > 100) & mask).sum(axis=1)/
                                        np.maximum(mask.sum(axis=1), 1), initial=0))
            # Single-liner support remains a soft cue, never a hard join.
            join = .75*liner_support*(1-best['score']) if len(runs) == 1 else .15*(1-best['score'])
        else:
            runs, join = [], 0.
        strong_split = (best['score'] >= parameters.strong_split_score and
                        best['coverage'] >= parameters.minimum_seam_coverage)
        label = 'split' if strong_split else ('join' if join-best['score'] > .3 else 'ambiguous')
        interfaces.append(dict(index=index, left_core_id=left['id'], right_core_id=right['id'],
                               search_rows=[a, b], seam_y=best['y'], seam_coverage=best['coverage'],
                               seam_contrast=best['contrast'], flank_radius=best['radius'],
                               split_score=best['score'], join_score=float(join), label=label,
                               strong_split=bool(strong_split), bright_run_count=len(runs),
                               coordinate_system='prepared_detection'))
    return interfaces


def path_cost(groups, interfaces):
    cuts = {g[-1] for g in groups[:-1]}
    return float(sum(1-(edge['split_score'] if i in cuts else edge['join_score'])
                     for i, edge in enumerate(interfaces)))


def fixed_contact_path(cores, interfaces, layers):
    """Place complete groups between measured contacts, leaving local gaps explicit."""
    paths = [dict(cost=0., groups=[], orphans=[])]
    for end in range(1, len(cores)+1):
        previous = paths[end-1]
        orphan = dict(cost=previous['cost'], groups=previous['groups'],
                      orphans=previous['orphans']+[end-1])
        start = end-layers
        if start < 0 or any(c.get('partial', False) for c in cores[start:end]):
            paths.append(orphan)
            continue
        internal = interfaces[start:end-1]
        if any(edge['strong_split'] or edge.get('unresolved_wave_bands') for edge in internal):
            paths.append(orphan)
            continue
        outside = [interfaces[i] for i in (start-1, end-1) if 0 <= i < len(interfaces)]
        previous = paths[start]
        penalty = sum(1-edge['join_score'] for edge in internal)
        penalty += .5*sum(1-edge['split_score'] for edge in outside)
        grouped = dict(cost=previous['cost']+penalty, groups=previous['groups']+[list(range(start, end))],
                       orphans=previous['orphans'])
        paths.append(min((grouped, orphan), key=lambda item: (len(item['orphans']), item['cost'])))
    return paths[-1]


def group_cores(cores, interfaces, parameters):
    """Return selected complete-board hypotheses, excluded partials and an audit.

    Automatic mode keeps the best partitions per board count, rather than a
    beam that can discard all alternate counts. Costs are uncalibrated support
    penalties, not likelihoods or posterior probabilities.
    """
    n = len(cores)
    if not n:
        return [], dict(mode='fixed' if parameters.flute_layers_per_board else 'auto',
                        count_range=[0, 0], count_hypotheses=[], alternatives=[],
                        partial_groups=[], unassigned_core_ids=[], ambiguous=False,
                        range_interpretation='conditional on detected visible cores; not a physical total bound')
    k = parameters.flute_layers_per_board
    paths = []
    partials = []
    conflict = False
    resync = k is not None and parameters.resync_at_visible_contacts
    if resync:
        selected = fixed_contact_path(cores, interfaces, k)
        paths.append(selected)
        conflict = bool(selected['orphans'])
        if conflict:
            partials = [dict(core_layer_ids=[cores[i]['id'] for i in selected['orphans']],
                             reason='unmatched_under_fixed_structure_and_contacts', counted=False)]
    elif k is not None:
        offsets = range(k) if cores[0].get('partial') else [0]
        for offset in offsets:
            groups = [list(range(i, i+k)) for i in range(offset, n-k+1, k)]
            assigned = {i for group in groups for i in group}
            orphan = [i for i in range(n) if i not in assigned]
            all_groups = ([list(range(offset))] if offset else [])+groups
            tail = [i for i in orphan if i >= offset]
            if tail:
                all_groups.append(tail)
            crosses = any(edge['strong_split'] and not any(g[-1] == i for g in all_groups[:-1])
                          for i, edge in enumerate(interfaces))
            invalid = [g for g in groups if any(interfaces[i]['strong_split'] for i in g[:-1])]
            if invalid:
                orphan = sorted(set(orphan) | {i for group in invalid for i in group})
                groups = [g for g in groups if g not in invalid]
            cost = path_cost(all_groups, interfaces)+4*sum(1 for g in all_groups if len(g) != k)
            paths.append(dict(cost=cost, groups=groups, orphans=orphan, conflict=crosses,
                              excluded_strong_boundary_groups=invalid))
        paths.sort(key=lambda p: p['cost'])
        selected = paths[0]
        conflict = selected['conflict'] or bool(selected['orphans'])
        if selected['orphans']:
            partials = [dict(core_layer_ids=[cores[i]['id'] for i in selected['orphans']],
                             reason=('strong_boundary_conflicts_with_fixed_structure' if selected['excluded_strong_boundary_groups']
                                     else 'fixed_layer_count_inconsistent_or_truncated'), counted=False)]
    else:
        # dp[end][count] stores up to two best observed contiguous partitions.
        dp = [dict() for _ in range(n+1)]
        dp[0][0] = [dict(cost=0., groups=[])]
        for end in range(1, n+1):
            for size in parameters.allowed_layers:
                start = end-size
                if start < 0 or any(edge['strong_split'] or edge.get('unresolved_wave_bands')
                                    for edge in interfaces[start:end-1]):
                    continue
                internal = sum(1-edge['join_score'] for edge in interfaces[start:end-1])
                boundary = 1-interfaces[start-1]['split_score'] if start else 0.
                for count, previous in dp[start].items():
                    target = dp[end].setdefault(count+1, [])
                    for path in previous:
                        target.append(dict(cost=path['cost']+internal+boundary,
                                           groups=path['groups']+[list(range(start, end))]))
                    target.sort(key=lambda p: p['cost'])
                    del target[2:]
        paths = sorted([p for entries in dp[n].values() for p in entries], key=lambda p: p['cost'])
        if not paths:
            # Contradictory observed splits/allowed structure must be visible.
            return [], dict(mode='auto', count_range=[0, n], count_hypotheses=[], alternatives=[],
                            partial_groups=[], unassigned_core_ids=[c['id'] for c in cores],
                            ambiguous=True, conflict=True, reason='no_feasible_partition',
                            range_interpretation='no feasible board grouping; not a physical total bound')
        selected = paths[0]
    best_cost = selected['cost']
    plausible = [p for p in paths if p['cost'] <= best_cost+parameters.ambiguity_margin+1e-8]
    count_costs = {}
    for path in paths:
        count = sum(not any(cores[i].get('partial', False) for i in g) for g in path['groups'])
        count_costs[count] = min(count_costs.get(count, float('inf')), path['cost'])
    plausible_counts = [count for count, cost in count_costs.items()
                        if cost <= best_cost+parameters.ambiguity_margin+1e-8]
    anchored = sum(edge['strong_split'] for edge in interfaces)
    bounds = [min(plausible_counts, default=0), max(plausible_counts, default=0)]
    # A forced maximum of three cores is not an observed board boundary.
    unanchored = k is None and any(
        interfaces[g[-1]]['split_score'] < .45 for g in selected['groups'][:-1])
    if unanchored:
        allowed = parameters.allowed_layers
        bounds = [min(bounds[0], math.ceil(n/max(allowed))), max(bounds[1], n//min(allowed))]
    ambiguous = conflict or len(plausible) > 1 or unanchored or bounds[0] != bounds[1]
    boards = []
    for group in selected['groups']:
        members = [cores[i] for i in group]
        if any(core.get('partial', False) for core in members):
            partials.append(dict(core_layer_ids=[c['id'] for c in members], reason='truncated_core', counted=False))
            continue
        start, end = group[0], group[-1]
        strong_sides = all(interfaces[i]['split_score'] >= .45
                           for i in (start-1, end) if 0 <= i < len(interfaces))
        state = 'observed' if not ambiguous and (k is not None or strong_sides) else 'uncertain'
        boards.append(dict(core_layer_ids=[c['id'] for c in members], core_indices=group,
                           core_layer_count=len(group), state=state,
                           score=float(np.mean([c['score'] for c in members]))))
    if partials:
        ambiguous = True
    alternatives = [dict(score_cost=float(p['cost']),
                         groups=[[cores[i]['id'] for i in group] for group in p['groups']])
                    for p in plausible[:8]]
    audit = dict(mode='fixed' if k is not None else 'auto', flute_layers_per_board=k,
                 allowed_layers=list(parameters.allowed_layers), selected_cost=float(best_cost),
                 count_range=bounds, count_hypotheses=[dict(count=count, score_cost=float(cost))
                                                      for count, cost in sorted(count_costs.items())],
                 alternatives=alternatives, partial_groups=partials,
                 unassigned_core_ids=[cores[i]['id'] for i in selected.get('orphans', [])],
                 ambiguous=bool(ambiguous), conflict=bool(conflict), strong_boundary_count=anchored,
                 unanchored_boundaries=bool(unanchored), score_interpretation='uncalibrated evidence penalty',
                 range_interpretation='conditional on detected visible cores and allowed structures; not a physical total bound')
    if resync:
        audit['resync_at_visible_contacts'] = True
    return boards, audit
