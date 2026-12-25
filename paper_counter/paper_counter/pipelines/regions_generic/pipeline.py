"""Generic region interpretation and validation policy."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os

from ...contracts import PipelineExecution
from ...shared.preparation import prepare_region_image,bright_core_bounds,attach_region_geometry
from .preparation import keep_unverified_angle, prepare_local_strip, retain_outer_layers
from .scan_regions import detect_narrow_scan

class GenericRegionsPipeline:
    pipeline_id='regions_generic_v1'

    def run(self,frame,recipe):
        cfg=recipe.to_counter_config()
        if cfg.auto_geometry_enabled and cfg.region_structure == 'auto' and cfg.region_signal_mode == 'three_strip':
            scan = detect_narrow_scan(frame, cfg)
            if scan is not None:
                return scan
        height, width = frame.image.shape[:2]
        large_scan = height * width >= 1_000_000 and (os.cpu_count() or 1) >= 4
        workers = ThreadPoolExecutor(max_workers=3, thread_name_prefix='paper-strips') if large_scan else nullcontext()
        with workers as executor:
            prepared = None
            if cfg.auto_geometry_enabled:
                prepared = prepare_local_strip(frame.image, cfg.narrow_width, cfg.geometry_target_spacing,
                                               auto_quarter_turn=frame.auto_quarter_turn, executor=executor)
            if prepared is None:
                prepared = prepare_region_image(frame.image, cfg, stack_locator=bright_core_bounds,
                                                auto_quarter_turn=frame.auto_quarter_turn,
                                                angle_estimator=keep_unverified_angle)
            if cfg.auto_geometry_enabled:
                prepared = retain_outer_layers(frame.image, prepared)
            varying_tilt = prepared.geometry.get('angle_estimation', {}).get('varies_along_stack', True)
            outer = prepared.geometry.get('outer_layer_crop_evidence', {})
            varying_tilt = varying_tilt or any(outer.get(side) is not None
                                              for side in ('full_axis_top_row', 'full_axis_bottom_row'))
            result = self.run_prepared(prepared.image, cfg, executor=executor, recover_close_layers=True,
                                       varying_tilt=varying_tilt)
        attach_region_geometry(result,prepared,frame.image,cfg)
        if prepared.geometry.get('spacing_estimation', {}).get('near_sampling_limit'):
            result.debug_info.setdefault('warnings', []).append(
                'The observed repeat is close to the sensor sampling limit. Check the inferred boundaries.')
            if result.debug_info['status'] == 'ok':
                result.debug_info['status'] = 'review_required'
        return PipelineExecution(result,prepared)

    def run_prepared(self,image,cfg,*,executor=None,recover_close_layers=False,varying_tilt=True):
        from ...shared.region_stages import run_region_stages
        return run_region_stages(image,cfg,lambda evidence:self.segment(evidence,cfg,recover_close_layers),
                                 self.semantic_warnings,self.validate,
                                 executor=executor, local_alignment=cfg.region_signal_mode == 'three_strip',
                                 varying_tilt=varying_tilt)

    @staticmethod
    def validate(boxes,bands,observation,debug):
        from ...region_postvalidation import validate_box_sequence
        return validate_box_sequence(boxes,bands,observation,debug)

    @staticmethod
    def segment(e,cfg,recover_close_layers=False):
        from ...shared.region_stages import RegionDecision
        if e.observation is None:return RegionDecision(e.optical_units,e.structure,None)
        if cfg.region_structure=='auto':
            from functools import partial
            from ...region_sequence import repair_sequence
            from .repeat_units import attach_repeat_evidence, review_scale, verify_pair_phase
            e = verify_pair_phase(e)
            recover_seams = None
            if recover_close_layers:
                from .narrow_seams import split_narrow_seams
                recover_seams = partial(split_narrow_seams, raw=e.aligned_raw, valid=e.valid)
            units,audit=repair_sequence(e.optical_units,e.bands,e.observation,e.proposals,e.pitch,
                pair_evidence_score=e.pair_evidence_score,structure_hint=e.structure,recover_seams=recover_seams,
                review_scale=partial(review_scale, evidence=e))
            attach_repeat_evidence(units, audit)
            structure=e.structure
            if audit.get('algorithm')=='supported_joint_resegmentation' and audit.get('scale_model'):
                e.identity['optical_structure_before_physical_sequence']=structure
                structure='paper_body'
        else:
            from ...region_thickness import repair_thickness
            units,audit=repair_thickness(e.optical_units,e.bands,e.observation,e.proposals,e.pitch)
            structure=e.structure
        return RegionDecision(units,structure,audit)

    @staticmethod
    def semantic_warnings(identity,selection,audit):
        warnings=[]
        if identity['ambiguous_pair_phase']:
            warnings.append('Pair phase is ambiguous; structure boxes do not prove physical paper identity.')
        if selection.get('physical_unit_ambiguous'):
            warnings.append('Physical unit cannot be uniquely identified from identical repeated bands; inspect or set region_structure explicitly.')
        return warnings
