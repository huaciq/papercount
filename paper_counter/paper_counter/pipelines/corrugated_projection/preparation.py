"""Native-resolution geometry with a composed, reversible single affine sample."""
from __future__ import annotations

import cv2
import numpy as np

from ...contracts import PreparedFrame
from ...preprocessing import to_gray
from ...paper_geometry import estimate_quarter_turn, stack_bounds, estimate_angle, rotation_matrix


def deskewed_row_bounds(image, valid, parameters):
    """Trim outer background with broad paper support and an illumination guard."""
    height, width = image.shape
    pixels = image[valid]
    if not pixels.size:
        return 0, height
    threshold, _ = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    minimum_brightness = 12 * (257 if image.dtype == np.uint16 else 1)
    bright_counts = np.count_nonzero((image > max(minimum_brightness, threshold)) & valid, axis=1)
    supported = np.flatnonzero(bright_counts >= .08 * width)
    if not supported.size:
        return 0, height
    # Preserve dim outer liners and the support of the downstream illumination blur.
    guard = max(parameters.padding_px, int(np.ceil(3 * parameters.illumination_sigma)))
    top = max(0, int(supported[0]) - guard)
    bottom = min(height, int(supported[-1]) + 1 + guard)
    return (top, bottom) if top + height - bottom >= parameters.padding_px else (0, height)


def prepare(image, parameters, *, auto_quarter_turn=True):
    gray = to_gray(image)
    if gray.size > parameters.max_pixels:
        raise ValueError('Projection image exceeds preparation.max_pixels')
    gray8 = gray if gray.dtype == np.uint8 else np.rint(gray.astype(np.float32)/257).astype(np.uint8)
    coarse = np.eye(3)
    quarter, axis, angle, angle_info = 0, {}, 0., {}
    located = False
    h, w = gray.shape
    x1, y1, x2, y2 = 0, 0, w, h
    oriented = gray8
    if parameters.automatic_geometry:
        if auto_quarter_turn:
            quarter, axis = estimate_quarter_turn(gray8)
        if quarter:
            oriented = cv2.rotate(gray8, cv2.ROTATE_90_COUNTERCLOCKWISE)
            coarse = np.array([[0., 1., 0.], [-1., 0., w-1.], [0., 0., 1.]])
        (x1, y1, x2, y2), located = stack_bounds(oriented, strict=True)
        if located:
            pad = parameters.padding_px
            x1, y1 = max(0, x1-pad), max(0, y1-pad)
            x2, y2 = min(oriented.shape[1], x2+pad), min(oriented.shape[0], y2+pad)
            # Bound only the Hough search. The line endpoint coordinates
            # still give sub-bin angles. Sample the native image below.
            roi = oriented[y1:y2, x1:x2]
            if parameters.fast_deskew:
                angle, angle_info = estimate_angle(roi, bounded_analysis=True,
                                                   analysis_limit=768, angle_bins=360)
                angle_info.update(analysis_limit_px=768, angle_step_degrees=.5)
            else:
                angle, angle_info = estimate_angle(roi, bounded_analysis=True)
            if abs(angle) < .25:
                angle = 0.
    rotation, shape = rotation_matrix(x2-x1, y2-y1, angle)
    matrix = rotation @ np.array([[1., 0., -x1], [0., 1., -y1], [0., 0., 1.]]) @ coarse
    refine = parameters.refine_stack_crop and located
    if refine:
        native_oriented = oriented if gray.dtype == np.uint8 else (np.rot90(gray) if quarter else gray)
        source = native_oriented[y1:y2, x1:x2]
        sampling = rotation
    else:
        source, sampling = gray, matrix
    if refine and angle == 0.:
        prepared = source.copy()
        valid = np.ones(source.shape, bool)
    else:
        prepared = cv2.warpAffine(source, sampling[:2], shape, flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpAffine(np.ones(source.shape, np.uint8), sampling[:2], shape,
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    deskewed_height, deskewed_width = prepared.shape
    top, bottom = 0, deskewed_height
    if refine:
        top, bottom = deskewed_row_bounds(prepared, valid, parameters)
        prepared, valid = prepared[top:bottom], valid[top:bottom]
        matrix[1, 2] -= top
    geometry = dict(enabled=parameters.automatic_geometry, applied=not np.allclose(matrix, np.eye(3)),
                    input_shape=list(image.shape), output_shape=list(prepared.shape),
                    coarse_rotation_ccw_degrees=quarter, rotation_degrees=float(angle),
                    axis_estimation=axis, angle_estimation=angle_info, stack_located=located,
                    crop_xyxy=[x1, y1, x2, y2], scale_x=1., scale_y=1.,
                    deskewed_shape=[deskewed_height, deskewed_width],
                    deskewed_crop_rows=[top, bottom], refined_stack_crop=refine,
                    input_to_detection=matrix.tolist(), detection_to_input=np.linalg.inv(matrix).tolist(),
                    detector_resampling_passes=1, source_top_touched=y1 == 0 and top == 0,
                    source_bottom_touched=y2 == oriented.shape[0] and bottom == deskewed_height,
                    geometry_method='native_wave_projection_single_affine')
    return PreparedFrame(prepared, geometry), valid
