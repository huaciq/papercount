"""Single-frame scan geometry and region boxes for narrow, dark-field images."""
from __future__ import annotations

import cv2
import numpy as np

from ...contracts import PipelineExecution, PreparedFrame
from ...models import PaperCountResult
from ...paper_geometry import estimate_quarter_turn
from ...preprocessing import to_gray
from ...shared.preparation import attach_region_geometry
from ...split_validation import has_gray_seam
from .contact_sections import resolve_contacts
from .contact_review import review_contacts
from .native_profiles import STEP, Profiles, Sections, measure_profiles, measure_sections


def _prepare(image, p: Profiles, turn, axis, requested_width):
    """Return the upright native strip and row map, keeping pixel centers explicit."""
    upright = np.rot90(image) if turn else image
    length, cross = upright.shape[:2]
    width = min(requested_width, cross)
    left = (cross - width) // 2
    right = left + width
    bottom = length - p.start
    top = bottom - len(p.signal)
    roi = upright[top:bottom, left:right].copy()

    # Only interpolate across stations. The center scan stays at sensor pitch.
    station = (np.arange(left, right, dtype=np.float32) - p.stations[0]) / STEP
    row = np.arange(len(roi), dtype=np.float32)
    xs, ys = np.meshgrid(row, station.astype(np.float32))
    mapping = cv2.remap(len(roi) - 1 - p.mapping[:, ::-1], xs, ys, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).T.copy()
    np.clip(mapping, 0., len(roi) - 1, out=mapping)

    forward = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    if turn:
        forward = forward @ np.array([[0., 1., 0.], [-1., 0., length - 1.], [0., 0., 1.]])
    rows = bottom - 1 - p.peaks[::-1]
    exterior = {
        'full_axis_top_row': int(rows[0]) if len(rows) > 1 and rows[1] - rows[0] > 4 * p.pitch else None,
        'full_axis_bottom_row': int(rows[-1]) if len(rows) > 1 and rows[-1] - rows[-2] > 4 * p.pitch else None,
    }
    if len(p.peaks):
        levels = p.aligned[:, p.peaks].mean(axis=0)
        margins = [p.start + p.mapping[:, p.peaks[0]].min(),
                   length - 1 - p.start - p.mapping[:, p.peaks[-1]].max()]
        exterior['sensor_margins_px'] = [float(x) for x in margins]
        exterior['check_field_of_view'] = any(
            gap < 1.5 * p.pitch or (gap < 5 * p.pitch and np.max(end) < .55 * np.median(levels))
            for gap, end in zip(margins, (levels[:2], levels[-2:])))
    geometry = dict(
        enabled=True, applied=True, input_shape=list(image.shape), output_shape=list(roi.shape),
        coarse_rotation_ccw_degrees=turn, axis_estimation=axis, rotation_degrees=0.,
        geometry_method='native_station_alignment', detector_resampling_passes=0,
        crop_xyxy=[left, top, right, bottom], outer_layer_crop_evidence=exterior,
        angle_estimation=dict(selected_source='local_stations', deskew_applied=False),
        spacing_estimation=dict(reliable=not p.overexposed, measured_spacing_px=p.pitch or None),
        scale_x=1., scale_y=1.,
        center_window=dict(x1=0, x2=width, width=width, requested_width=requested_width,
                           coordinate_system='native detection strip'),
        input_to_detection=forward.tolist(), detection_to_input=np.linalg.inv(forward).tolist(),
    )
    return PreparedFrame(roi, geometry), mapping


def _review_splits(scan, p, sections, contacts=None, width=None):
    """Sample the original sensor rows at the proposed cut before emitting boxes."""
    reviews = []
    for j in np.flatnonzero(sections.split):
        cut = int(round(sections.seam[j] - .5))
        # Include both shoulders, without crossing into an adjacent peak.
        radius = max(2, round(.55 * p.pitch))
        lo = max(int(p.cuts[j]), cut - radius)
        hi = min(int(p.cuts[j + 1]) + 1, cut + radius + 1)
        positions = p.mapping[:, lo:hi] + p.start
        left = np.floor(positions).astype(int)
        frac = positions - left
        left = np.clip(left, 0, scan.shape[1] - 1)
        right = np.minimum(left + 1, scan.shape[1] - 1)
        rows = p.stations[:, None, None] + np.arange(STEP) - STEP // 2
        a = scan[rows, left[..., None]].mean(axis=2)
        b = scan[rows, right[..., None]].mean(axis=2)
        aligned = a + frac * (b - a)
        strips = np.stack([group.mean(axis=0) for group in np.array_split(aligned, 3)])
        keep = hi - lo >= 3 and has_gray_seam(strips, cut - lo, p.pitch)
        # A continuous notch may lie entirely within a single third.
        contact = (contacts or {}).get(j)
        if contact and not keep:
            if contact['decision'] in ('aligned_fragments', 'confirmed_fragments', 'clipped_spacing_estimate'):
                keep = True
            else:
                middle = .5 * (sections.left[j] + sections.right[j])
                keep = any(run['columns'] > .10 * width and
                           abs(middle - run['offset_px'] - sections.seam[j]) <= max(1., .2 * p.pitch)
                           for run in contact['fragments'])
                if not keep:
                    contact['decision'] = 'keep_single'
        sections.split[j] = keep
        reviews.append(dict(source_band=int(len(p.peaks)-1-j), kept=bool(keep),
                            scan_cut=float(sections.seam[j]), seam_support=float(sections.support[j])))
    return reviews


def _boxes(p: Profiles, s: Sections, mapping, reviews):
    h, w = mapping.shape
    boxes = []
    # Number in detection coordinates, opposite to the raw camera scan.
    for j in reversed(range(len(p.peaks))):
        split = bool(s.split[j])
        edges = [h - s.right[j], h - s.left[j]]
        if split:
            edges.insert(1, h - s.seam[j])
        for top, bottom in zip(edges, edges[1:]):
            i = len(boxes)
            rect = [0., float(top), float(w), float(bottom)]
            boxes.append(dict(
                id=f'region_{i:05d}', number=i+1, detection_xyxy=rect, aligned_xyxy=rect.copy(),
                score=float(6 * p.coverage[j]), structure='paper_body', band_ids=[len(p.peaks)-1-j],
                evidence=dict(station_coverage=float(p.coverage[j]), seam_support=float(s.support[j]),
                              foreground_widths=s.widths[j].tolist(), prominence=float(p.prominence[j])),
                physical_sheet_identity='thickness_inferred' if split else 'unverified',
                thickness_inferred=split, partial=False,
                rectangle_interpretation='shared_horizontal_body_sections; curved boundaries stored separately',
            ))
            if s.contact_score is not None:
                boxes[-1]['evidence']['contact_score'] = float(s.contact_score[j])
            if j in reviews:
                boxes[-1]['evidence']['contact_review'] = reviews[j]

    # Match the exclusive edge convention used by region_outlines.
    columns = [w // 6, w // 2, 5 * w // 6]
    cuts = np.array([b['detection_xyxy'][1::2] for b in boxes]) - .5
    rows = np.arange(h)
    samples = np.stack([np.interp(cuts, rows, mapping[:, x]) for x in columns], axis=-1) + .5
    for box, boundaries in zip(boxes, samples):
        box['boundary_samples'] = {
            name: [dict(x=x, y=float(y)) for x, y in zip(columns, boundary)]
            for name, boundary in zip(('top', 'bottom'), boundaries)
        }
    return boxes


def _result(prepared, p, s, mapping, cfg, scan):
    image = prepared.image
    h, w = image.shape[:2]
    reviews = {} if p.overexposed else review_contacts(image, mapping, p, s)
    split_reviews = [] if p.overexposed else _review_splits(scan, p, s, reviews, mapping.shape[1])
    boxes = [] if p.overexposed else _boxes(p, s, mapping, reviews)
    initial, count = len(p.peaks), len(boxes)
    inferred = 2 * (count - initial)
    centers = [round((b['detection_xyxy'][1] + b['detection_xyxy'][3]) / 2) for b in boxes]
    confidence = float(p.coverage.mean()) if initial else 0.
    warnings = ['Boxes count explicit image structures; legacy edge-count ground truth is not automatically compatible.']
    if inferred:
        warnings.append(f'{inferred} regions use thickness-led subdivision; their physical sheet identity is inferred, not independently observed.')
    if prepared.geometry['outer_layer_crop_evidence'].get('check_field_of_view'):
        warnings.append('Check framing and lighting at the end of the stack. Outer sheets may be missing.')
    if p.overexposed:
        warnings = ['Overexposure has erased paper boundaries. Discard this count and recapture at lower exposure.']
        audit = None
    else:
        audit = dict(algorithm=s.method, before_count=initial, after_count=count,
                     normal_height=float(s.normal_widths[1]), normal_widths=s.normal_widths.tolist())
        audit['profile_policy'] = ('native_width' if s.contact_score is None else
                                   'dim_aggregate' if np.median(p.aligned[:, p.peaks].mean(axis=0)) < 156.
                                   else 'local_score')
        audit['fragment_splits'] = sum(r['decision'] == 'aligned_fragments' for r in reviews.values())
        audit['fragment_confirmations'] = sum(r['decision'] == 'confirmed_fragments' for r in reviews.values())
        audit['isolated_marks'] = sum(r['decision'] == 'isolated_mark' for r in reviews.values())
        estimates = sum(r['decision'] == 'clipped_spacing_estimate' for r in reviews.values())
        audit['spacing_estimates'] = estimates
        if estimates:
            warnings.append(f'{estimates} splits inferred from local spacing under saturation; '
                            'no independent dark seam was visible. Check these estimates.')
    debug = dict(
        algorithm='narrow_regions', image_shape=list(image.shape), image_dtype=str(image.dtype),
        roi=dict(x1=0, y1=0, x2=w, y2=h), gradient_polarity='region', period=p.pitch or None,
        median_local_period=None, count=count, confidence=confidence,
        status='insufficient_evidence' if p.overexposed else 'review_required',
        warnings=warnings, mean_peak_spacing=float(np.mean(np.diff(centers))) if centers else None,
        raw_candidate_count=initial, local_boundary_alignment=True, region_boxes=boxes,
        region_detection=dict(
            unit='supported_physical_body_sections', structure='paper_body', unit_locked_for_image=True,
            requested_structure=cfg.region_structure, signal_mode=cfg.region_signal_mode,
            count_source='selected_complete_region_boxes', station_count=len(p.stations),
            station_centers=p.stations.tolist(), background_gaps_are_free=True, period_creates_boxes=False,
            glare_fraction=p.glare_fraction, overexposed=p.overexposed, thickness_postprocess=audit, split_reviews=split_reviews,
        ),
        count_breakdown=dict(confirmed=0, uncertain=count-inferred, thickness_inferred=inferred,
                             estimated_total=count),
        stage_counts=dict(raw_profile_bands=initial, complete_structure_proposals=initial,
                          selected_initial_units=initial, before_thickness_resegmentation=initial,
                          after_thickness_resegmentation=count, postvalidation_count=count,
                          postvalidation_removed=0, final_count=count, final_filter_removed=0),
    )
    artifacts = dict(roi=image, region_aligned=p.aligned[:, ::-1].T, region_profile=p.signal[::-1],
                     region_mapping=mapping)
    return PaperCountResult(count, centers, [], [], [], p.pitch or None, 'region', confidence, debug,
                            artifacts, region_boxes=boxes)


def detect_narrow_scan(frame, cfg):
    """Use native measurements only for an elongated, resolved dark-field scan."""
    h, w = frame.image.shape[:2]
    if max(h, w) < 6 * min(h, w):
        return None
    # A custom sampling width or target pitch explicitly requests the
    # configurable strip pipeline. The native path never rescales the scan.
    if cfg.narrow_width != 225 or cfg.geometry_target_spacing != 14.:
        return None
    gray = to_gray(frame.image)
    turn, axis = 0, {'enabled': False}
    if frame.auto_quarter_turn:
        turn, axis = estimate_quarter_turn(gray)
        axis['enabled'] = True
    scan = gray if turn else np.rot90(gray, -1)
    if scan.shape[0] >= scan.shape[1]:
        # A blown-out strip can erase every gradient used for orientation.
        # Probe the long axis solely to reject glare. Do not infer a count
        # or override a manually selected direction from aspect ratio.
        if not frame.auto_quarter_turn or axis.get('reliable'):
            return None
        turn = 90 if w > h else 0
        p = measure_profiles(gray if turn else np.rot90(gray, -1))
        if p is None or not p.overexposed:
            return None
        axis.update(chosen_ccw_degrees=turn, uses_image_aspect_ratio=True,
                    method='overexposure_check')
    else:
        p = measure_profiles(scan)
    if p is None:
        return None
    if p.overexposed:
        sections = None
    elif p.pitch <= 7.5 or (p.pitch <= 8.5 and np.median(p.aligned[:, p.peaks].mean(axis=0)) < 210.):
        p, sections = resolve_contacts(p)
    else:
        sections = measure_sections(p)
        if sections is None:
            return None

    prepared, mapping = _prepare(frame.image, p, turn, axis, cfg.narrow_width)
    result = _result(prepared, p, sections, mapping, cfg, scan)

    attach_region_geometry(result, prepared, frame.image, cfg)
    return PipelineExecution(result, prepared)
