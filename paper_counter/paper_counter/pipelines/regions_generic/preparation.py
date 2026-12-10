"""Select a supported source strip before rectifying tilted paper layers."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from ...contracts import PreparedFrame
from ...paper_geometry import estimate_quarter_turn, measure_spacing, stack_bounds
from ...preprocessing import to_gray


@dataclass(frozen=True)
class _Tile:
    top: int
    bottom: int
    angle: float
    coherence: float
    energy: float
    spacing: float | None


@dataclass(frozen=True)
class _Strip:
    left: int
    right: int
    tiles: list[_Tile]
    layers: list[_Tile]
    angle: float
    angle_mad: float
    spacing: float
    score: float


def _strip_evidence(gray, gx, gy, edges, left, right):
    tiles = []
    for top, bottom in zip(edges[:-1], edges[1:]):
        dx, dy = gx[top:bottom, left:right], gy[top:bottom, left:right]
        xx, yy = dx * dx, dy * dy
        energy = xx + yy
        cap = float(np.percentile(energy, 90))
        # A fixture edge or glare must not outweigh the repeated layers.
        weight = np.minimum(1., cap / np.maximum(energy, 1e-6))
        xx, yy, xy = (float(np.sum(v * weight)) for v in (xx, yy, dx * dy))
        coherence = math.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-6)
        angle = math.degrees(.5 * math.atan2(-2 * xy, yy - xx))
        spacing = None
        if coherence >= .45 and abs(angle) <= 35:
            spacing, _ = measure_spacing(gray[top:bottom, left:right])
        tiles.append(_Tile(int(top), int(bottom), angle, coherence, cap, spacing))

    layers = [tile for tile in tiles if tile.spacing is not None]
    if len(layers) < math.ceil(.6 * len(tiles)):
        return None
    angles = np.asarray([tile.angle for tile in layers])
    angle = float(np.median(angles))
    mad = float(np.median(abs(angles - angle)))
    spacing = float(np.median([tile.spacing for tile in layers]))
    score = sum((tile.bottom - tile.top) * tile.coherence for tile in layers) / (1 + mad / 4)
    return _Strip(left, right, tiles, layers, angle, mad, spacing, score)


def _choose_strip(gray, gx, gy, edges, width, target_spacing):
    span = gray.shape[1]
    analysis_width = min(width, span)
    starts = np.unique(np.rint(np.linspace(0, span - analysis_width, 9)).astype(int))
    candidates = []
    for x in starts:
        left = int(x)
        strip = _strip_evidence(gray, gx, gy, edges, left, left + analysis_width)
        if strip is not None:
            candidates.append(strip)
    for strip in sorted(candidates, key=lambda item: (-item.score, abs(item.left + item.right - span))):
        scale = float(np.clip(target_spacing / strip.spacing, 1, 4))
        native_width = min(analysis_width, max(16, round(width / scale)))
        left = (strip.left + strip.right - native_width) // 2
        if native_width == analysis_width:
            return strip
        refined = _strip_evidence(gray, gx, gy, edges, left, left + native_width)
        if refined is not None and len(refined.layers) >= .7 * len(strip.layers):
            return refined
    return None


def _background_limit(strip, vertical_gradient, *, start):
    """Move a stack endpoint inward only across a sustained quiet margin."""
    supported = strip.layers
    if len(supported) < 6:
        return None
    edge = supported[0] if start else supported[-1]
    index = strip.tiles.index(edge)
    outer = strip.tiles[:index] if start else strip.tiles[index + 1:]
    inside_energy = float(np.median([tile.energy for tile in supported]))
    # The tile next to the supported area can contain the transition itself.
    quiet = outer[:-1] if start else outer[1:]
    if len(quiet) < 2 or max(tile.energy for tile in quiet) >= .18 * inside_energy:
        return None
    # Refine within the transition tile and its neighbor. Keep extra rows
    # around the measured onset so weak terminal layers can still be detected.
    top, bottom = (outer[-1].top, edge.bottom) if start else (edge.top, outer[0].bottom)
    gy = vertical_gradient[top:bottom, strip.left:strip.right]
    row_energy = np.percentile(gy * gy, 75, axis=1)
    guard = max(5, round(2 * strip.spacing))
    smoothed = cv2.blur(row_energy[:, None], (1, guard)).ravel()
    active = np.flatnonzero(smoothed > .08 * inside_energy)
    if not len(active):
        return None
    return top + int(active[0]) - guard if start else top + int(active[-1]) + guard + 1


def _rectified_stack_rows(image, spacing):
    """Find sustained layer contrast at the ends of the rectified strip."""
    gray = to_gray(image).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5, .65)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    profile = np.percentile(gy * gy, 75, axis=1)
    profile = cv2.blur(profile[:, None], (1, max(3, round(spacing)))).ravel()
    active = np.flatnonzero(profile > .05 * np.quantile(profile, .7))
    if not len(active):
        return 0, len(profile)
    # Smoothing over a full repeat keeps gaps within weak terminal sheets.
    guard = max(2, round(.3 * spacing))
    top, bottom = max(0, int(active[0]) - guard), min(len(profile), int(active[-1]) + guard + 1)
    return (top if top >= spacing else 0,
            bottom if len(profile) - bottom >= spacing else len(profile))


def prepare_local_strip(image, width, target_spacing, *, auto_quarter_turn):
    """Rectify a supported raw strip when tilt or a quiet margin warrants it.

    The y shear keeps the same source columns from the first layer to the
    last. A rigid rotation of a tall band would move the sampling station
    sideways across the stack. The detector still aligns residual curvature
    within the prepared strip.
    """
    gray = to_gray(image)
    coarse = np.eye(3)
    turn, axis = 0, {'enabled': False}
    if auto_quarter_turn:
        turn, axis = estimate_quarter_turn(gray)
        axis['enabled'] = True
        if turn:
            coarse = np.array([[0., 1., 0.], [-1., 0., gray.shape[1] - 1.], [0., 0., 1.]])
            gray = np.rot90(gray)

    (x1, y1, x2, y2), located = stack_bounds(gray, strict=True)
    if not located or x2 - x1 < 16:
        return None
    analysis_top, analysis_bottom = max(0, y1 - 24), min(gray.shape[0], y2 + 24)
    sample = gray[analysis_top:analysis_bottom, x1:x2]
    height = sample.shape[0]
    tile_height = max(85, min(150, height // 20))
    edges = np.rint(np.linspace(0, height, max(1, height // tile_height) + 1)).astype(int)
    smoothed = cv2.GaussianBlur(sample.astype(np.float32), (0, 0), 1.5, .65)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    strip = _choose_strip(sample, gx, gy, edges, width, target_spacing)
    if strip is None:
        return None

    left, right = x1 + strip.left, x1 + strip.right
    native_width = right - left
    slope = math.tan(math.radians(strip.angle))
    # A full repeat of vertical drift across the strip can mix neighboring
    # layers. The normal path remains available for nearly level stacks.
    tilted = abs(slope) * (native_width - 1) >= strip.spacing
    top_limit = _background_limit(strip, gy, start=True)
    bottom_limit = _background_limit(strip, gy, start=False)
    top = max(y1, analysis_top + top_limit) if top_limit is not None else y1
    bottom = min(y2, analysis_top + bottom_limit) if bottom_limit is not None else y2
    if not tilted and top == y1 and bottom == y2:
        return None

    if tilted:
        # A tilted stack can start earlier or end later at this station than
        # it does in the full-width foreground envelope.
        (_, band_top, _, band_bottom), band_located = stack_bounds(gray[:, left:right], strict=True)
        if band_located:
            if top_limit is None:
                top = min(top, band_top)
            if bottom_limit is None:
                bottom = max(bottom, band_bottom)

    corner_shift = abs(slope) * (native_width - 1) / 2
    guard = max(12, round(2 * strip.spacing)) + corner_shift
    top = max(-corner_shift, top - guard)
    bottom = min(gray.shape[0] + corner_shift, bottom + guard)
    scale = float(np.clip(target_spacing / strip.spacing, 1, 4))
    output_width = min(width, round((x2 - x1) * scale))
    output_height = min(32766, round((bottom - top) * scale))
    sx, sy = output_width / native_width, output_height / (bottom - top)
    center = (left + right - 1) / 2
    local = np.array([[sx, 0., -sx * left + (sx - 1) / 2],
                      [-sy * slope, sy, sy * (slope * center - top) + (sy - 1) / 2],
                      [0., 0., 1.]])
    forward = local @ coarse
    prepared = cv2.warpAffine(image, forward[:2], (output_width, output_height), flags=cv2.INTER_CUBIC)
    if prepared.ndim == 3 and prepared.shape[2] == 4:
        # The opaque input was validated by to_gray. Padding is opaque too.
        prepared[:, :, 3] = np.iinfo(prepared.dtype).max
    if len(strip.layers) >= 4:
        row_start, row_end = _rectified_stack_rows(prepared, strip.spacing * sy)
        prepared = prepared[row_start:row_end]
        forward[1, 2] -= row_start
        bottom = top + row_end / sy
        top += row_start / sy
    geometry = {
        'enabled': True, 'applied': True, 'input_shape': list(image.shape), 'output_shape': list(prepared.shape),
        'coarse_rotation_ccw_degrees': turn, 'axis_estimation': axis,
        'geometry_method': 'source_strip_then_local_shear', 'detector_resampling_passes': 1,
        'crop_xyxy': [left, max(0, math.floor(top - corner_shift)),
                      right, min(gray.shape[0], math.ceil(bottom + corner_shift))],
        'angle_analysis_crop_xyxy': [left, analysis_top, right, analysis_bottom],
        'rotation_degrees': strip.angle,
        'angle_estimation': {'reliable': True, 'selected_source': 'source_strip',
                             'angle_mad_degrees': strip.angle_mad, 'supported_tiles': len(strip.layers),
                             'total_tiles': len(strip.tiles)},
        'spacing_estimation': {'reliable': True, 'measured_spacing_px': strip.spacing},
        'scale_x': sx, 'scale_y': sy, 'target_spacing_px': target_spacing,
        'center_window': {'x1': 0, 'x2': output_width, 'width': output_width,
                          'requested_width': width, 'coordinate_system': 'rectified detection strip'},
        'input_to_detection': forward.tolist(), 'detection_to_input': np.linalg.inv(forward).tolist(),
    }
    return PreparedFrame(prepared, geometry)
