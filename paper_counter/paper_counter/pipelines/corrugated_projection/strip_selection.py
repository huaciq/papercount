"""Select a wide-enough vertical strip based on visible flute evidence."""
from __future__ import annotations

import cv2
import numpy as np

from ...contracts import PreparedFrame
from .observations import coherent_wave_activity, projection_source, projection_support_mask, wave_gradients


def coherent_wave_strength(raw, support, preparation):
    """Prefer coherent oblique edges to flat liners and isolated fiber texture."""
    source = projection_source(raw, preparation)
    strength, _ = coherent_wave_activity(*wave_gradients(source), 1.6)
    strength *= support
    positive = strength[strength > 0]
    if positive.size:
        np.minimum(strength, np.percentile(positive, 98, overwrite_input=True), out=strength)
    return strength


def rank_strips(image, valid, preparation, width):
    """Evaluate image quality across the stack height before any count is made."""
    _, stack_width = image.shape
    raw = image.astype(np.float32)
    if image.dtype == np.uint16:
        raw *= 255./65535
    values = image[valid] if image.dtype == np.uint8 else raw[valid].astype(np.uint8)
    if not values.size:
        return []
    threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (raw > max(12., threshold)) & valid
    paper_rows = bright.sum(axis=1) >= .08 * stack_width
    row_ids = np.flatnonzero(paper_rows)
    if not row_ids.size:
        return []

    # Compare every candidate on the same paper rows to favor end-to-end visibility.
    support = projection_support_mask(valid, paper_rows)
    strength = coherent_wave_strength(raw, support, preparation)
    blocks = np.array_split(row_ids, min(8, len(row_ids)))
    block_means = np.array([strength[rows].mean(axis=0) for rows in blocks])
    saturated = ((raw >= 250) & valid)[row_ids].sum(axis=0)
    valid_counts = valid[row_ids].sum(axis=0)
    # Each candidate spans the same rows. Prefix sums avoid rescanning
    # nearly identical 255-column windows for every new starting column.
    prefix = cv2.integral(bright[row_ids].view(np.uint8), sdepth=cv2.CV_32S)

    extent = stack_width-width
    starts = sorted({*range(0, extent, max(1, width//12)), extent//2, extent})
    lefts = np.asarray(starts)
    horizontal = prefix[:, lefts+width]-prefix[:, lefts]
    coverages = np.mean(np.diff(horizontal, axis=0) >= .08*width, axis=0)
    candidates = []
    for left, coverage in zip(starts, coverages):
        right = left+width
        block_scores = block_means[:, left:right].mean(axis=1)
        mean = float(np.mean(block_scores))
        weaker = float(np.percentile(block_scores, 25))
        row_coverage = float(coverage)
        valid_area = int(valid_counts[left:right].sum())
        clipping = float(saturated[left:right].sum()/max(1, valid_area))
        score = (.55*mean+.45*weaker) * row_coverage * (1-.65*clipping)
        candidates.append(dict(x1=left, x2=right, score=score, mean_wave_strength=mean,
                               lower_quartile_wave_strength=weaker, paper_row_coverage=row_coverage,
                               saturated_fraction=clipping, valid_fraction=valid_area/(width*len(row_ids))))
    return candidates


def crop_best_strip(prepared, valid, preparation):
    width = preparation.strip_width_px
    height, stack_width = prepared.image.shape
    if stack_width <= width:
        selection = dict(requested_width_px=width, selected_x1=0, selected_x2=stack_width,
                         applied=False, reason='stack_width_at_most_requested', candidates=[])
        prepared.geometry['strip_selection'] = selection
        return prepared, valid

    middle = (stack_width-width)//2
    candidates = rank_strips(prepared.image, valid, preparation, width)
    selected = max(candidates, key=lambda item: (item['score'], -abs(item['x1']-middle)), default=None)
    left = selected['x1'] if selected else middle
    right = left+width
    confirmed_quality = selected is not None and selected['score'] > 0
    selection = dict(requested_width_px=width, selected_x1=left, selected_x2=right, applied=True,
                     score=selected['score'] if selected else 0.,
                     reason='best_wave_visibility' if confirmed_quality else 'no_measurable_wave_quality',
                     coordinate_system='deskewed_stack_before_strip', candidates=candidates)
    geometry = dict(prepared.geometry, strip_selection=selection, applied=True,
                    stack_shape_before_strip=[height, stack_width], output_shape=[height, width])
    mapping = np.asarray(geometry['input_to_detection'])
    mapping[0, 2] -= left
    geometry.update(input_to_detection=mapping.tolist(), detection_to_input=np.linalg.inv(mapping).tolist())
    return PreparedFrame(prepared.image[:, left:right], geometry), valid[:, left:right]
