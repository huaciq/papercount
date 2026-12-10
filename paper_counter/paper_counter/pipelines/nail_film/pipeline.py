"""Apply the existing regions detector to the selected film crop."""
import numpy as np

from ...contracts import PipelineExecution, PreparedFrame
from ...shared.preparation import attach_region_geometry
from ..regions_generic.pipeline import GenericRegionsPipeline
from .preparation import prepare_film_image


def _spacing_ratio(result, spacing):
    return result.period / spacing if result.period is not None else None


def _retry_narrow_sample(detector, result, prepared, config):
    """Resample near the band's center when wide sampling splits repeated stripes."""
    geometry = prepared.geometry
    film = geometry['film_band']
    spacing = film['prepared_stripe_spacing_px']
    width = prepared.image.shape[1]
    sample_width = max(16, round(3.5 * film['native_stripe_spacing_px']))
    if sample_width >= width:
        return result, prepared

    forward = np.asarray(geometry['input_to_detection'])
    centerline = np.asarray(film['centerline_xy'])
    center = np.median(centerline @ forward[0, :2] + forward[0, 2])
    left = int(np.clip(round(center - sample_width / 2), 0, width - sample_width))
    right = left + sample_width
    image = prepared.image[:, left:right].copy()
    candidate = detector.run_prepared(image, config)
    ratio = _spacing_ratio(candidate, spacing)
    centers = [(box['detection_xyxy'][1] + box['detection_xyxy'][3]) / 2 for box in candidate.region_boxes]
    gaps = np.diff(centers) / spacing
    support = float(np.mean((gaps >= 0.65) & (gaps <= 1.35))) if gaps.size else 0.0
    reaches_film_ends = bool(centers and centers[-1] - centers[0] >= 0.75 * image.shape[0])
    accepted = ratio is not None and 0.8 <= ratio <= 1.2 and support >= 0.75 and reaches_film_ends
    film['narrow_sample_retry'] = {
        'prepared_crop_x_range': [left, right],
        'full_crop_count': result.count,
        'candidate_count': candidate.count,
        'candidate_spacing_ratio': ratio,
        'candidate_supported_gap_fraction': support,
        'accepted': accepted,
    }
    if not accepted:
        return result, prepared

    forward[0, 2] -= left
    narrowed = dict(geometry, output_shape=list(image.shape), input_to_detection=forward.tolist(),
                    detection_to_input=np.linalg.inv(forward).tolist())
    return candidate, PreparedFrame(image, narrowed)


class NailFilmRegionsPipeline:
    pipeline_id = 'nail_film_regions_v1'

    def run(self, frame, recipe):
        params = recipe.parameters
        config = recipe.to_counter_config()
        prepared, crop = prepare_film_image(frame.image, params.target_spacing_px, params.smoothing_spacing_ratio,
                                            auto_quarter_turn=frame.auto_quarter_turn)
        detector = GenericRegionsPipeline()
        result = detector.run_prepared(prepared.image, config)
        film = prepared.geometry['film_band']
        spacing = film['prepared_stripe_spacing_px']
        ratio = _spacing_ratio(result, spacing)
        if ratio is None or not 0.7 <= ratio <= 1.4:
            result, prepared = _retry_narrow_sample(detector, result, prepared, config)
        attach_region_geometry(result, prepared, frame.image, config)
        result.artifacts['film_crop'] = crop

        ratio = _spacing_ratio(result, spacing)
        film['detected_spacing_ratio'] = ratio
        if ratio is None or not 0.7 <= ratio <= 1.4:
            result.debug_info['warnings'].append('Review film boxes against the stripe spacing measured before detection.')
        return PipelineExecution(result, prepared)
