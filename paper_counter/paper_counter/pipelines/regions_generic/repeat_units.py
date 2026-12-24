"""Check competing physical periods against independent lateral observations."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks


def _correlations(signals, period):
    # Remove slow shading. Use the same samples and the best nearby integer
    # shift for each hypothesis; a slight scale drift should not decide it.
    centered = signals - gaussian_filter1d(signals, period, axis=1)

    def best(step):
        scores = []
        for lag in range(max(1, round(.9*step)), min(centered.shape[1], round(1.1*step)+1)):
            a, b = centered[:, :-lag], centered[:, lag:]
            energy = np.sqrt(np.sum(a*a, axis=1) * np.sum(b*b, axis=1))
            scores.append(np.sum(a*b, axis=1) / np.maximum(energy, 1e-6))
        return np.max(scores, axis=0)

    return best(.5*period), best(period)


def verify_pair_phase(e):
    """Resolve a one-band shift only with measured complete alternatives.

    When a dark outer gap was treated as the interior, both ends can be
    orphaned. Accept the other phase only if its internal valleys are
    consistently above the darker gaps on BOTH sides, in multiple strips.
    Do not extrapolate an unseen crest across a missing observation.
    """
    if e.structure != 'double_bright' or len(e.optical_units) < 8:
        return e
    members = [i for u in e.optical_units for i in u['band_ids']]
    if members != list(range(1, len(e.bands)-1)):
        return e
    signal = e.observation['raw_signals']
    weight = e.observation['weights']
    centers = np.rint([b['center'] for b in e.bands]).astype(int)
    valleys = np.array([signal[:, a:b+1].min(axis=1) for a, b in zip(centers, centers[1:])]).T
    neighbors = np.pad(valleys, ((0, 0), (1, 1)), constant_values=-np.inf)
    contrast = np.ptp(signal, axis=1)[:, None]
    inner = valleys - np.maximum(neighbors[:, :-2], neighbors[:, 2:]) > .12*contrast
    flank = np.minimum(signal[:, centers[:-1]], signal[:, centers[1:]])
    active = np.minimum(weight[:, centers[:-1]], weight[:, centers[1:]]) >= .12
    support = inner & active & (flank-valleys > .2*contrast)
    starts = np.flatnonzero(support.sum(axis=0) >= 2)
    if [int(i) for start in starts for i in (start, start+1)] != list(range(len(centers))):
        return e
    options = {tuple(u['band_ids']): u for u in e.proposals}
    pairs = [options.get((i, i+1)) for i in starts]
    if any(p is None for p in pairs):
        return e
    from ...region_joint import joint_boundaries
    units, _ = joint_boundaries(pairs, e.bands, e.observation)
    e.identity['phase_correction'] = dict(reason='exterior_gaps_darker_in_multiple_strips',
                                           previous_ids=[u['id'] for u in e.optical_units],
                                           selected_ids=[u['id'] for u in units])
    return replace(e, optical_units=units)


def _paired_evidence(e, centers, pitch):
    """Verify ordered two-lobe proposals, not even/odd array indices."""
    signal = e.observation['raw_signals']
    weights = e.observation['weights']
    low, high = np.percentile(signal, [5, 95], axis=1)
    scale = np.maximum(1., high-low)
    a, b = np.clip(np.rint(centers).astype(int), 0, signal.shape[1]-1).T
    # Both flanks must be observed in the same strip, with a real depression
    # between them. Ignore disabled strips and badly stretched proposals.
    inside = np.array([signal[:, i:j+1].min(axis=1) for i, j in zip(a, b)]).T
    shallow = np.minimum(signal[:, a], signal[:, b])
    depth = (shallow - inside) / scale[:, None]
    active = (np.minimum(weights[:, a], weights[:, b]) >= .12) & (high-low >= 8.)[:, None]
    for strip, (left, right) in enumerate(e.observation['bounds']):
        active[strip] &= (e.valid[a, left:right] & e.valid[b, left:right]).mean(axis=1) >= .5
    present = active & (depth >= .25) & ((b-a) >= .25*pitch) & ((b-a) <= .8*pitch)
    short, full = _correlations(signal, pitch)
    votes = (full >= .35) & (full-short >= .1) & (present.mean(axis=1) >= .7)
    stability = np.mean(np.abs(np.diff(centers.mean(axis=1)) / pitch - 1.) <= .18)
    consensus = (votes.sum() >= 2 and stability >= .75 and
                 np.mean(present.sum(axis=0) >= 2) >= .75)
    return dict(kind='paired_ridges', confirmed=bool(consensus), pitch=float(pitch),
                short_correlations=short.tolist(), full_correlations=full.tolist(),
                supporting_strips=int(votes.sum()), stable_fraction=float(stability),
                pairs=[dict(band_ids=list(unit['band_ids']), centers=pair.tolist(),
                            valley_gray=float(np.median(valley)), relative_depth=float(np.median(level)),
                            supporting_strips=int(count))
                       for unit, pair, valley, level, count in
                       zip(e.optical_units, centers, inside.T, depth.T, present.sum(axis=0))])


def _separator_support(e, pitch):
    """Inspect narrow shadows at a complete repeat and halfway between.

    A broad dark interior can have high contrast but will not have two
    bright shoulders only a small fraction of a cycle away. Measure this
    before taking a horizontal mean, to retain interrupted openings.
    """
    raw = e.aligned_raw
    step = max(2, round(.11*pitch))
    rows = np.arange(step, len(raw)-step)
    blurred = gaussian_filter1d(raw.astype(np.float32), .075*pitch, axis=1)
    low, high = np.percentile(blurred[e.valid], [5, 95])
    flank = np.minimum(blurred[rows-step], blurred[rows+step])
    valid = e.valid[rows-step] & e.valid[rows] & e.valid[rows+step]
    dip = np.zeros(raw.shape, bool)
    dip[rows] = valid & (flank-blurred[rows] > max(5., .18*(high-low)))
    # Allow one pixel of residual curvature across the width.
    dip = maximum_filter1d(dip, 3, axis=0)
    coverage = dip.mean(axis=1)
    anchors, _ = find_peaks(coverage, height=.65, distance=.65*pitch)
    stable = np.abs(np.diff(anchors)/pitch - 1.) <= .18
    middle = ((anchors[1:]+anchors[:-1])//2)[stable]
    if len(middle) < 6 or len(middle)*pitch < .4*len(raw):
        return None
    radius = round(.12*pitch)
    samples = middle[:, None] + np.arange(-radius, radius+1)
    probes = samples[np.arange(len(middle)), np.argmax(coverage[samples], axis=1)]
    support = np.array([(dip[probes, i:j].mean(axis=1) >= .18) & (weight[probes] >= .12)
                        for (i, j), weight in zip(e.observation['bounds'], e.observation['weights'])])
    return dict(kind='separator_spacing', pitch=float(pitch), confirmed=False,
                span_fraction=float(len(probes)*pitch/len(raw)),
                absent_fraction=float(np.mean(coverage[probes] < .12)),
                intermediate_fraction=float(np.mean(support.sum(axis=0) >= 2)),
                median_coverage=float(np.median(coverage[probes])),
                probe_rows=probes.tolist(), anchors=anchors.tolist())


def _consensus_mask(signal, period, fraction):
    # The ordinary foreground model accepts a single stripe. In a verified
    # repeat, use the median to keep glare in one stripe from filling gaps.
    levels = np.median(signal, axis=0)
    lo, hi = np.percentile(levels, [1, 92])
    threshold = lo + fraction*(hi-lo)
    mask = binary_closing(levels > threshold, structure=np.ones(2))
    starts, ends = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).T
    for start, end in zip(starts, ends):
        if end-start < .25*period:
            mask[start:end] = False
    return mask, float(threshold)


def _review_single(e, period, model):
    """Resolve near-octave conflicts only with independent boundary support."""
    original = period, model, None
    best = model['candidates'][0]
    pitch = best['period']
    centers = np.array([e.bands[u['band_ids'][0]]['center'] for u in e.optical_units])
    spacing = np.median(np.diff(centers))
    if (not 8. <= pitch <= len(e.aligned_raw)/8 or not .38*pitch <= spacing <= .62*pitch
            or best['acf'] < .2 or e.valid.mean() < .7):
        return original
    signals = e.observation['raw_signals']
    # Several well-separated blocks at low resolution. Dilation into an
    # empty gap can add a spurious half-cycle at the end of each block.
    if (e.pitch and 1.8 <= e.pitch/pitch <= 2.2 and period == pitch
            and best['acf'] > .4 and model['native_step'] <= .65*pitch):
        short, full = _correlations(signals, pitch)
        if np.sum((full > .2) & (full-short > .15)) >= 2:
            mask, threshold = _consensus_mask(signals, period, .15)
            gaps = np.flatnonzero(np.diff(np.r_[False, mask, False]))[1:-1].reshape(-1, 2)
            if np.sum(np.diff(gaps, axis=1) >= .25*pitch) >= 2:
                review = dict(kind='block_edges', confirmed=True, pitch=pitch,
                              short_correlations=short.tolist(), full_correlations=full.tolist(),
                              foreground_threshold=threshold)
                return period, dict(model, repeat_review=review), mask
    if not e.pitch or abs(e.pitch/pitch-1.) > .2:
        return original
    review = _separator_support(e, pitch)
    if not review:
        return original
    # A regular set of full-width cuts, but no repeatable intermediate
    # shadows. Resolve the weak intensity recurrence by the measured cuts.
    if (review['span_fraction'] >= .65 and review['absent_fraction'] >= .7 and
            review['intermediate_fraction'] < .25 and best['acf'] < .35):
        chosen, reason = best, 'solid_separators_without_intermediate_cut'
    # The reverse error: a strong long cycle can conceal a regular series
    # of interrupted cuts. Do not break an independently verified pair.
    elif (period == pitch and e.pair_evidence_score is not None and e.pair_evidence_score < 3.
          and review['intermediate_fraction'] >= .85 and .35 <= review['median_coverage'] < .65):
        near = [c for c in model['candidates'] if abs(2*c['period']/pitch-1.) <= .12]
        if not near:
            return original
        chosen = min(near, key=lambda c: abs(c['period']-spacing))
        reason = 'repeated_interrupted_separators'
    else:
        return original
    mask, threshold = _consensus_mask(signals, chosen['period'], 1./3.)
    if mask.mean() < .4:
        return original
    period, model = _choose(model, chosen, reason)
    review.update(confirmed=True, foreground_threshold=threshold, decision=reason)
    return period, dict(model, repeat_review=review), mask


def review_scale(period, model, *, evidence):
    """Return the chosen scale, audit and optional multi-strip support mask."""
    e = evidence
    if len(e.optical_units) < 8 or not model['candidates']:
        return period, model, None
    if e.structure != 'double_bright':
        return _review_single(e, period, model)
    centers = np.array([[e.bands[i]['center'] for i in u['band_ids']] for u in e.optical_units])
    pitch = float(np.median(np.diff(centers.mean(axis=1))))
    if not 6. <= pitch <= len(e.aligned_raw)/6:
        return period, model, None
    review = _paired_evidence(e, centers, pitch)
    model = dict(model, repeat_review=review)
    # Keep a good existing partition exactly intact. A preferred long period
    # must already be a credible raw recurrence, not a newly invented lag.
    if review['confirmed'] and 1.65 <= pitch/period <= 2.35:
        compatible = [c for c in model['candidates'] if abs(c['period']/pitch-1.) <= .10]
        if compatible:
            best = max(compatible, key=lambda c: c['acf'])
            if best['acf'] >= .35 and best['acf'] >= model['selected']['acf']+.08:
                period, model = _choose(model, best, 'multi_strip_complete_motif')
    return period, model, None


def _choose(model, best, reason):
    selected = dict(best, selection_override=reason)
    return selected['period'], dict(model, selected=selected, selection_reason=reason,
                                    previous_selection=model['selected'])


def attach_repeat_evidence(units, audit):
    """Link measurements only to boxes containing both observed crests."""
    model = audit.get('scale_model') or {}
    review = model.get('repeat_review') or {}
    if not review.get('confirmed') or review['kind'] != 'paired_ridges':
        return
    if abs(audit['normal_height']/review['pitch']-1.) > .15:
        return
    pairs = {p['band_ids'][0]: p for p in review['pairs']}
    for u in units:
        matches = [pairs[i] for i in u['band_ids'] if i in pairs and
                   pairs[i]['band_ids'][1] in u['band_ids']]
        if len(matches) == 1:
            u['evidence']['repeat_unit'] = matches[0]
