"""Observed corrugated seams outrank a perfectly uniform thickness sequence."""
from __future__ import annotations

import numpy as np


def select_observed_partition(positions, seams, dark_prefix, reference, skip_costs=None):
    """Choose among measured cuts, charging for skipped supported boundaries.

    ``positions`` contains only the measured body ends and seam coordinates.
    There is no maximum body height, fallback grid, or requested sheet count.
    Passing no skip costs reproduces the original duration-only objective.
    """
    costs = np.full(len(positions), np.inf)
    parent = np.full(len(positions), -1, int)
    costs[0] = 0.
    prefix = None
    if skip_costs is not None:
        weights = np.asarray(skip_costs, dtype=float)
        if weights.shape != (len(seams),) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError('Each observed seam needs one finite nonnegative skip cost')
        prefix = np.r_[0., np.cumsum(np.r_[0., weights, 0.])]
    for end in range(1, len(positions)):
        starts = np.arange(end)
        heights = positions[end]-positions[starts]-dark_prefix[positions[end]]+dark_prefix[positions[starts]]
        z = abs(heights/reference-1.)/.35
        duration = 2*(np.sqrt(1+z*z)-1)
        boundary = 0. if end == len(positions)-1 else .5+2*(1-seams[end-1]['coverage'])
        values = costs[starts]+duration+boundary
        if prefix is not None:
            values += prefix[end]-prefix[starts+1]
        pick = int(np.argmin(values))
        costs[end], parent[end] = float(values[pick]), int(starts[pick])
    indices = [len(positions)-1]
    while indices[-1] > 0:
        indices.append(int(parent[indices[-1]]))
    return indices[::-1], float(costs[-1])


def strong_seam_skip_costs(seams, observation, parameters):
    """Use raw-gray coverage, depth and web absence, independently of height."""
    contrast = float(observation['contrast'])
    evidence = []
    for seam in seams:
        strong = (seam['coverage'] >= parameters.minimum_coverage
                  and seam['bright_web_fraction'] <= parameters.maximum_web_fraction
                  and seam['gray_depth'] >= parameters.minimum_relative_depth*contrast)
        evidence.append(dict(y=int(seam['y']), coverage=float(seam['coverage']),
                             gray_depth=float(seam['gray_depth']),
                             bright_web_fraction=float(seam['bright_web_fraction']),
                             strong_transverse_evidence=bool(strong),
                             skip_cost=float(parameters.strong_seam_skip_cost if strong else 0.)))
    return [item['skip_cost'] for item in evidence], dict(
        algorithm='measured_seam_skip_cost', parameters=parameters.to_dict(),
        seam_evidence=evidence, creates_boundaries=False,
        strong_seams_are_soft_evidence=True)


def segment_evidence_guided(raw, valid, bands, units, pitch, parameters):
    from ...corrugated_regions import segment_corrugated_bodies

    def policy(seams, observation):
        return strong_seam_skip_costs(seams, observation, parameters)

    output, audit = segment_corrugated_bodies(raw, valid, bands, units, pitch,
                                             seam_skip_policy=policy)
    audit['algorithm'] = 'evidence_guided_corrugated_body_sections_v2'
    selection = audit.get('boundary_selection')
    if selection is not None:
        selected = set(audit['selected_seams'])
        for evidence in selection['seam_evidence']:
            evidence['selected'] = evidence['y'] in selected
        selection['skipped_strong_seams'] = [e for e in selection['seam_evidence']
                                             if e['strong_transverse_evidence'] and not e['selected']]
    return output, audit
