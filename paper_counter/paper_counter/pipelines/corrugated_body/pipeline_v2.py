"""Versioned corrugated strategy retaining strongly observed contact seams."""
from ...contracts import PipelineExecution
from ...shared.preparation import prepare_region_image, bright_core_bounds, attach_region_geometry
from .parameters_v2 import CorrugatedBoundaryParameters


class CorrugatedBodyV2Pipeline:
    pipeline_id = 'corrugated_body_v2'

    def run(self, frame, recipe):
        cfg = recipe.to_counter_config()
        prepared = prepare_region_image(frame.image, cfg, stack_locator=bright_core_bounds,
                                        auto_quarter_turn=frame.auto_quarter_turn)
        result = self.run_prepared(prepared.image, cfg, recipe.parameters.segmentation)
        attach_region_geometry(result, prepared, frame.image, cfg)
        return PipelineExecution(result, prepared)

    def run_prepared(self, image, cfg, parameters=None):
        from ...shared.region_stages import run_region_stages
        if parameters is None:
            parameters = CorrugatedBoundaryParameters()
        return run_region_stages(image, cfg, lambda evidence: self.segment(evidence, parameters),
                                 self.semantic_warnings, self.validate)

    @staticmethod
    def validate(boxes, bands, observation, debug):
        from ...region_postvalidation import validate_box_sequence
        return validate_box_sequence(boxes, bands, observation, debug)

    @staticmethod
    def segment(e, parameters):
        from ...shared.region_stages import RegionDecision
        from .segmentation import segment_evidence_guided
        units, audit = segment_evidence_guided(e.aligned_raw, e.valid, e.bands,
                                              e.optical_units, e.pitch, parameters)
        e.identity['optical_structure_before_physical_sequence'] = e.structure
        return RegionDecision(units, 'paper_body', audit)

    @staticmethod
    def semantic_warnings(identity, selection, audit):
        unresolved = (audit or {}).get('unresolved_contact_regions', [])
        if unresolved:
            return [f'{len(unresolved)} wide corrugated bodies lack another observed seam; touching sheets may remain merged.']
        return []
