"""Wave-projection strategy, independent of the existing seam segmenter."""
from __future__ import annotations

import numpy as np

from ...contracts import PipelineExecution
from ...models import PaperCountResult, PeakCandidate
from .preparation import prepare
from .observations import observe
from .grouping import measure_interfaces, group_cores
from .strip_selection import crop_best_strip
from .strip_verification import mark_unresolved_gaps, recover_neighbor_waves


class CorrugatedProjectionPipeline:
    pipeline_id = 'corrugated_wave_projection_v1'

    def run(self, frame, recipe):
        p = recipe.parameters
        prepared, valid = prepare(frame.image, p.preparation, auto_quarter_turn=frame.auto_quarter_turn)
        stack_before_strip = None
        if p.preparation.strip_width_px is not None:
            stack_before_strip = prepared.image
            valid_before_strip = valid
            prepared, valid = crop_best_strip(prepared, valid, p.preparation)
        cores, quality, arrays = observe(prepared.image, valid, p.preparation, p.observation, prepared.geometry)
        if stack_before_strip is not None:
            arrays['stack_before_strip'] = stack_before_strip
            if p.observation.verify_strip_structure:
                cores = recover_neighbor_waves(cores, quality, arrays, stack_before_strip, valid_before_strip,
                                               prepared.geometry, p)
        interfaces = measure_interfaces(cores, arrays['raw'], valid, p.grouping)
        unresolved = []
        if p.observation.verify_strip_structure:
            unresolved = mark_unresolved_gaps(cores, interfaces, quality, p.observation.minimum_mean_wave_activity)
        boards, grouping = group_cores(cores, interfaces, p.grouping)
        h, w = prepared.image.shape
        foreground = np.flatnonzero(arrays['foreground_rows'])
        body_top = int(foreground[0]) if len(foreground) else 0
        body_bottom = int(foreground[-1]+1) if len(foreground) else h
        if cores and unresolved:
            body_top = max([body_top]+[band['bottom'] for band in unresolved if band['bottom'] <= cores[0]['top']])
            body_bottom = min([body_bottom]+[band['top'] for band in unresolved if band['top'] >= cores[-1]['bottom']])
        for left, right, edge in zip(cores, cores[1:], interfaces):
            proposed = edge['seam_y']+.5
            boundary = float(np.clip(proposed, left['bottom'], right['top']))
            edge['box_boundary_y'] = boundary
            edge['box_boundary_constrained'] = abs(boundary-proposed) > 1e-8
            edge['box_boundary_source'] = ('envelope_constrained' if edge['box_boundary_constrained'] else
                                           ('raw_contact' if edge['split_score'] >= .45 else 'envelope_gap'))
            gap = edge.get('unresolved_wave_bands', [])
            if gap:
                edge['upper_box_end_y'] = min(boundary, min(start for start,end in gap))
                edge['lower_box_start_y'] = max(boundary, max(end for start,end in gap))
        boxes = []
        for number, board in enumerate(boards, 1):
            first, last = board['core_indices'][0], board['core_indices'][-1]
            top = (interfaces[first-1].get('lower_box_start_y', interfaces[first-1]['box_boundary_y'])
                   if first else min(body_top, cores[first]['top']))
            bottom = (interfaces[last].get('upper_box_end_y', interfaces[last]['box_boundary_y'])
                      if last < len(interfaces) else max(body_bottom, cores[last]['bottom']))
            constrained = any(interfaces[i]['box_boundary_constrained']
                              for i in (first-1,last) if 0 <= i < len(interfaces))
            inferred_from_neighbor = any(cores[i].get('recovery',{}).get('method') == 'liner_corridor'
                                         for i in board['core_indices'])
            if not quality.get('scale_stable', False) or constrained or inferred_from_neighbor:
                board['state'] = 'uncertain'
            boxes.append(dict(id=f'board:{number}', number=number, structure='wave_grouped_board',
                              detection_xyxy=[0., float(top), float(w), float(bottom)],
                              aligned_xyxy=[0., float(top), float(w), float(bottom)],
                              score=board['score'], instance_state=board['state'],
                              core_layer_ids=board['core_layer_ids'], core_layer_count=board['core_layer_count'],
                              boundary_geometry='shared constrained cuts; raw seam positions retained in interfaces',
                              thickness_inferred=False, grouping_mode=grouping['mode']))
        warnings = []
        if not cores:
            warnings.append('No validated alternating wave layer is visible; count is not a verified physical total.')
        if grouping.get('ambiguous'):
            warnings.append('Board grouping is ambiguous or incomplete; inspect core assignments and conditional count range.')
        if not quality.get('scale_stable', True):
            warnings.append('Wave activity bands change with smoothing scale; layer identity requires review.')
        if quality.get('saturation_ge250_fraction', 0) > .45:
            warnings.append('Large clipped bright areas can conceal wave layers or board interfaces.')
        if quality.get('rejected_bands'):
            warnings.append(f"{len(quality['rejected_bands'])} activity bands failed raw wave/support checks.")
        if any(band.get('recovery',{}).get('method') == 'liner_corridor' for band in cores):
            warnings.append('A weak local band was confirmed between the same two adjacent cores in neighboring strips.')
        if any(edge['box_boundary_constrained'] for edge in interfaces):
            warnings.append('Some raw troughs intersect activity envelopes; shared box cuts are constrained and require review.')
        status = 'insufficient_evidence' if not cores else ('review_required' if warnings else 'ok')
        confirmed = sum(b['instance_state'] == 'observed' for b in boxes)
        core_peaks = [PeakCandidate(int(round(c['center'])), c['score'], c['score'], float(c['height']),
                                    c['window_support'], source='wave_activity') for c in cores]
        centers = [(b['detection_xyxy'][1]+b['detection_xyxy'][3])*.5 for b in boxes]
        score = float(np.mean([b['score'] for b in boxes])) if boxes else 0.
        debug = dict(algorithm='corrugated_wave_projection', count=len(boxes), confidence=score, status=status,
                     image_shape=list(prepared.image.shape), image_dtype=str(prepared.image.dtype),
                     input_original_shape=list(frame.image.shape), roi=dict(x1=0, y1=0, x2=w, y2=h),
                     coordinate_system='prepared detection image; x2/y2 exclusive; geometry maps to input',
                     geometry_preprocessing=prepared.geometry, warnings=warnings,
                     gradient_polarity='wave_activity', polarity_scores=dict(positive=dict(score=score), negative=dict(score=0.)),
                     mean_peak_spacing=float(np.mean(np.diff(centers))) if len(centers) > 1 else None,
                     raw_candidate_count=len(cores)+len(quality.get('rejected_bands', [])),
                     count_breakdown=dict(confirmed=confirmed, uncertain=len(boxes)-confirmed, estimated_total=len(boxes)),
                     count_interpretation='selected complete-board hypothesis; inspect status, alternatives and excluded partial groups',
                     wave_projection=dict(core_layers=cores, interfaces=interfaces, grouping=grouping, quality=quality,
                                          intermediate_count_unit='flute_layer', final_count_unit='board',
                                          uses_expected_count=False, period_creates_layers=False))
        result = PaperCountResult(len(boxes), [int(round(c)) for c in centers], core_peaks, [], [], None,
                                  'wave_activity', score, debug, arrays, region_boxes=boxes)
        return PipelineExecution(result, prepared)
