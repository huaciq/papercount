"""Select a supported source strip before rectifying tilted paper layers."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
from scipy.signal import find_peaks

from ...contracts import PreparedFrame
from ...paper_geometry import estimate_quarter_turn, measure_spacings, stack_bounds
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


def _sampling_scale(spacing, target_spacing):
    # Interpolating by a few percent changes the sampled valley depth without
    # materially increasing the number of pixels per layer.
    return 1. if spacing >= .9 * target_spacing else min(4., target_spacing / spacing)


def _strip_evidence(gray, gx, gy, edges, left, right):
    statistics, samples = [], {}
    for index, (top, bottom) in enumerate(zip(edges[:-1], edges[1:])):
        dx, dy = gx[top:bottom, left:right], gy[top:bottom, left:right]
        xx, yy = dx * dx, dy * dy
        energy = xx + yy
        cap = float(np.percentile(energy, 90))
        # A fixture edge or glare must not outweigh the repeated layers.
        weight = np.minimum(1., cap / np.maximum(energy, 1e-6))
        xx, yy, xy = (float(np.sum(v * weight)) for v in (xx, yy, dx * dy))
        coherence = math.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-6)
        angle = math.degrees(.5 * math.atan2(-2 * xy, yy - xx))
        if coherence >= .45 and abs(angle) <= 35:
            samples.setdefault(bottom - top, []).append((index, gray[top:bottom, left:right]))
        statistics.append((int(top), int(bottom), angle, coherence, cap))

    spacings = [None] * len(statistics)
    for group in samples.values():
        measured = measure_spacings(np.stack([image for _, image in group]))
        for (index, _), (spacing, _) in zip(group, measured):
            spacings[index] = spacing
    tiles = [_Tile(*stats, spacing) for stats, spacing in zip(statistics, spacings)]

    layers = [tile for tile in tiles if tile.spacing is not None]
    if len(layers) < math.ceil(.6 * len(tiles)):
        return None
    angles = np.asarray([tile.angle for tile in layers])
    angle = float(np.median(angles))
    mad = float(np.median(abs(angles - angle)))
    spacing = float(np.median([tile.spacing for tile in layers]))
    score = sum((tile.bottom - tile.top) * tile.coherence for tile in layers) / (1 + mad / 4)
    return _Strip(left, right, tiles, layers, angle, mad, spacing, score)


def _short_period_strip(gray, width):
    """Check for a short fundamental hidden by a longer correlation peak.

    Close to the sampling limit, a shift by one column can make a
    two-pixel repeat almost disappear. Measure several independent native
    profiles before enlarging the image. Never infer a count from a spectrum.
    """
    h, w = gray.shape
    aperture = max(16, round(width / 4))
    if h < 64 or w < 3 * aperture:
        return None
    starts = np.linspace(0, w-aperture, min(33, 1+(w-aperture)//(aperture//2))).round().astype(int)
    profiles = np.stack([gray[:, i:i+aperture].mean(axis=1, dtype=np.float32) for i in starts])
    dy = np.diff(profiles, axis=1)
    energy = np.mean(dy*dy, axis=1)
    two = dy[:, 1:] + dy[:, :-1]
    # At very small pitches adjacent differences cancel across two rows.
    alternating = np.mean(two*two, axis=1) < energy
    if np.count_nonzero(alternating) < len(starts)/2:
        return None
    freq = np.fft.rfftfreq(h-1)
    power = abs(np.fft.rfft(dy, axis=1))**2
    peaks = freq[np.argmax(power, axis=1)]
    fraction = power[:, freq >= .34].sum(axis=1) / np.maximum(power.sum(axis=1), 1.)
    contrast = np.count_nonzero(abs(dy) > .04*np.iinfo(gray.dtype).max, axis=1)
    supported = alternating & (peaks >= .34) & (fraction > .52) & (contrast >= 12)
    if np.count_nonzero(supported) < len(starts)/2:
        return None
    frequency = np.median(peaks[supported])
    usable = supported & (abs(peaks-frequency) < .035)
    if np.count_nonzero(usable) < max(3, len(starts)/3):
        return None
    best = np.argmax(energy*usable)
    return int(starts[best]), aperture, float(1./frequency), int(usable.sum())


def _choose_strip(gray, gx, gy, edges, width, target_spacing, executor=None):
    span = gray.shape[1]
    analysis_width = min(width, span)
    starts = np.unique(np.rint(np.linspace(0, span - analysis_width, 9)).astype(int)).tolist()
    def assess(left):
        return _strip_evidence(gray, gx, gy, edges, left, left + analysis_width)
    measured = map(assess, starts) if executor is None else executor.map(assess, starts)
    candidates = [strip for strip in measured if strip is not None]
    for strip in sorted(candidates, key=lambda item: (-item.score, abs(item.left + item.right - span))):
        scale = _sampling_scale(strip.spacing, target_spacing)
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


def _outer_layer(gray, left, right, limit, spacing, slope, direction):
    """Verify a narrow ridge near the crop boundary at source resolution."""
    inside, outside = 6 * spacing, 3.5 * spacing
    offsets = (-inside, outside) if direction > 0 else (-outside, inside)
    start = max(0, math.floor(limit + offsets[0]))
    stop = min(gray.shape[0], math.ceil(limit + offsets[1]))
    rows = np.arange(start, stop)
    relative = (rows - limit) * direction
    searchable = relative >= -.4 * spacing
    reference = relative < -spacing
    if np.count_nonzero(searchable) < 3 or np.count_nonzero(reference) < 3:
        return None

    # Sample the short search window in the same direction as the final
    # strip. The full image is still resampled only when producing the ROI.
    width = right - left
    center = (width - 1) / 2
    shift = abs(slope) * center
    source_top = max(0, math.floor(start - shift))
    source_bottom = min(gray.shape[0], math.ceil(stop + shift))
    transform = np.array([[1., 0., 0.], [-slope, 1., slope * center + source_top - start]])
    patch = cv2.warpAffine(gray[source_top:source_bottom, left:right], transform, (width, len(rows)),
                           flags=cv2.INTER_LINEAR)
    observations = []
    floor = .025 * np.iinfo(gray.dtype).max
    for strip in np.array_split(patch, 3, axis=1):
        profile = np.median(strip, axis=1)
        low, high = np.percentile(profile[reference], [10, 90])
        peaks, _ = find_peaks(profile, prominence=max(floor, .14 * (high - low)),
                              width=(1., max(2., spacing)))
        observations.append(rows[peaks[searchable[peaks]]])

    tolerance = max(1., .23 * spacing)
    candidates = [row for lane in observations for row in lane
                  if sum(np.any(abs(other - row) <= tolerance) for other in observations) >= 2]
    if not candidates:
        return None
    return int(min(candidates, key=lambda row: direction * (row - limit)))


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


def _distant_layer_bounds(gray, left, right, top, bottom, spacing, slope):
    """Find paper-like ridges throughout the rows that would be trimmed."""
    width = right - left
    center = (width - 1) / 2
    stations = np.rint(np.linspace(.10, .90, 5) * (width - 1)).astype(int)
    height = gray.shape[0]
    first = min(height, max(0, math.ceil(top)))
    last = min(height, max(first, math.floor(bottom)))
    rows = np.r_[np.arange(first), np.arange(last, height)]
    if not len(rows) or last - first < 3:
        return None, None

    profiles = np.median(gray[:, left + stations[:, None] + np.arange(-1, 2)], axis=2).T
    peak_rows = np.zeros((len(stations), height), dtype=np.uint8)
    floor = .025 * np.iinfo(gray.dtype).max
    for station, profile in enumerate(profiles):
        low, high = np.percentile(profile[first:last], [10, 90])
        peaks, _ = find_peaks(profile, prominence=max(floor, .10 * (high - low)),
                              width=(.8, max(2., spacing)), wlen=max(5, round(3 * spacing) | 1))
        peak_rows[station, peaks] = 1

    tolerance = max(1, round(.16 * spacing))
    support = cv2.dilate(peak_rows, np.ones((1, 2 * tolerance + 1), dtype=np.uint8))
    radius = math.ceil(.6 * (width - 1))
    distances = stations - center
    possible = np.zeros(height, dtype=np.uint8)
    for station, distance in enumerate(distances):
        reach = math.ceil(abs(distance) * radius / (width - 1))
        possible += cv2.dilate(support[station:station + 1], np.ones((1, 2 * reach + 1), dtype=np.uint8))[0]
    rows = rows[possible[rows] >= 4]
    if not len(rows):
        return None, None

    station_ids = np.arange(len(stations))[:, None]
    upper, lower = None, None
    from_above = rows < top
    # A detached sheet can lean differently from the dense stack. Check a
    # common ridge across the strip, allowing its own local slope.
    for drift in range(-radius, radius + 1, max(1, tolerance)):
        offsets = np.rint(distances * drift / (width - 1)).astype(int)
        sample_rows = rows + offsets[:, None]
        valid = (sample_rows >= 0) & (sample_rows < height)
        votes = support[station_ids, sample_rows.clip(0, height - 1)] & valid
        rectified_rows = sample_rows - slope * distances[:, None]
        outside = np.where(from_above, rectified_rows < top - tolerance, rectified_rows >= bottom + tolerance)
        outside_votes = np.count_nonzero(votes & outside, axis=0)
        observed = rows[(np.count_nonzero(votes, axis=0) >= 4) & (outside_votes >= 2)]
        if not len(observed):
            continue
        skew = abs(drift - slope * (width - 1)) / 2
        if observed[0] < top:
            edge = float(observed[0] - skew)
            upper = edge if upper is None else min(upper, edge)
        if observed[-1] >= bottom:
            edge = float(observed[-1] + skew)
            lower = edge if lower is None else max(lower, edge)
    return upper, lower


def _warp_strip(image, forward, width, height):
    strip = cv2.warpAffine(image, forward[:2], (width, height), flags=cv2.INTER_CUBIC)
    if strip.ndim == 3 and strip.shape[2] == 4:
        # The opaque input was validated by to_gray. Padding is opaque too.
        strip[:, :, 3] = np.iinfo(strip.dtype).max
    return strip


def keep_unverified_angle(gray, bounded_analysis=True):
    """Leave fallback strips unsheared when no source-strip tilt was verified."""
    return 0., dict(reliable=False, reason='no_supported_source_strip')


def retain_outer_layers(image, prepared):
    """Expand the chosen strip if the removed source rows contain paper edges."""
    gray = to_gray(image)
    geometry = prepared.geometry
    forward = np.array(geometry['input_to_detection'])
    local = forward
    if geometry.get('coarse_rotation_ccw_degrees'):
        local = forward @ np.array([[0., -1., gray.shape[1] - 1.], [1., 0., 0.], [0., 0., 1.]])
        gray = np.rot90(gray)

    height, width = prepared.image.shape[:2]
    sx, sy = float(local[0, 0]), float(local[1, 1])
    source_left = (-.5 - local[0, 2]) / sx + .5
    left = max(0, round(source_left))
    right = min(gray.shape[1], round(source_left + width / sx))
    if right - left < 16:
        return prepared
    center = (left + right - 1) / 2
    slope = -float(local[1, 0]) / sy
    top = float((-.5 - local[1, 2] - local[1, 0] * center) / sy + .5)
    bottom = top + height / sy
    spacing = geometry.get('spacing_estimation', {}).get('measured_spacing_px')
    if spacing is None:
        spacing = geometry.get('target_spacing_px', 14.) / sy
    distant_top, distant_bottom = _distant_layer_bounds(gray, left, right, top, bottom, spacing, slope)
    if distant_top is None and distant_bottom is None:
        return prepared

    corner_shift = abs(slope) * (right - left - 1) / 2
    margin = max(3., .85 * spacing)
    target_top = top if distant_top is None else max(-corner_shift, distant_top - margin)
    target_bottom = bottom if distant_bottom is None else min(gray.shape[0] + corner_shift, distant_bottom + margin)
    extra_top = max(0, math.ceil((top - target_top) * sy))
    extra_bottom = max(0, math.ceil((target_bottom - bottom) * sy))
    if not (extra_top or extra_bottom):
        return prepared

    top -= extra_top / sy
    bottom += extra_bottom / sy
    forward[1, 2] += extra_top
    height += extra_top + extra_bottom
    if height > 32766:
        factor = 32766 / height
        forward[1] *= factor
        forward[1, 2] += (factor - 1) / 2
        sy *= factor
        height = 32766
    strip = _warp_strip(image, forward, width, height)
    evidence = dict(geometry.get('outer_layer_crop_evidence', {}),
                    full_axis_top_row=distant_top, full_axis_bottom_row=distant_bottom)
    return PreparedFrame(strip, dict(geometry,
        crop_xyxy=[left, max(0, math.floor(top - corner_shift)),
                   right, min(gray.shape[0], math.ceil(bottom + corner_shift))],
        outer_layer_crop_evidence=evidence, output_shape=list(strip.shape), scale_y=sy,
        input_to_detection=forward.tolist(), detection_to_input=np.linalg.inv(forward).tolist()))


def prepare_local_strip(image, width, target_spacing, *, auto_quarter_turn, executor=None):
    """Select a raw strip and rectify only tilt supported by its own layers.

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
    strip = _choose_strip(sample, gx, gy, edges, width, target_spacing, executor)
    if strip is None:
        return None
    # An integer lag can lock onto the second or third repeat. Cross-check
    # across x in native samples before any interpolation of the paper edges.
    sampling = {}
    if strip.spacing >= 3. and target_spacing >= 12.:
        short = _short_period_strip(sample, width)
        if short is not None:
            x, aperture, spacing, votes = short
            sampling = dict(near_sampling_limit=True, supporting_profiles=votes,
                            initial_spacing_px=strip.spacing, spectral_spacing_px=spacing)
            selected = _strip_evidence(sample, gx, gy, edges, x, x+aperture)
            if selected is not None:
                strip = replace(selected, spacing=spacing)
            elif strip.spacing >= 1.75*spacing:
                # A dominant higher harmonic may be the only detectable
                # integer lag. Do not borrow an angle from another strip.
                strip = _Strip(x, x+aperture, [], [], 0., 0., spacing, 0.)

    left, right = x1 + strip.left, x1 + strip.right
    native_width = right - left
    measured_slope = math.tan(math.radians(strip.angle))
    drift = abs(measured_slope) * (native_width - 1)
    measurable = drift >= max(.75, .4 * strip.spacing)
    low_angle, high_angle = np.percentile([tile.angle for tile in strip.layers] or [0.], [10, 90])
    drift_spread = (math.tan(math.radians(high_angle)) - math.tan(math.radians(low_angle))) * (native_width - 1)
    # The initial shear is useful only if one slope describes most of the
    # stack. Leave differing sections to the row-varying alignment.
    agreeing_tiles = sum(
        tile.angle * strip.angle > 0 and
        abs(math.tan(math.radians(tile.angle)) - measured_slope) * (native_width - 1) <= .5 * strip.spacing
        for tile in strip.layers
    )
    consistent = (bool(strip.layers) and agreeing_tiles >= math.ceil(.75 * len(strip.layers))
                  and abs(strip.angle) >= 2 * strip.angle_mad)
    tilted = measurable and consistent
    slope = measured_slope if tilted else 0.
    top_limit = _background_limit(strip, gy, start=True)
    bottom_limit = _background_limit(strip, gy, start=False)
    top = max(y1, analysis_top + top_limit) if top_limit is not None else y1
    bottom = min(y2, analysis_top + bottom_limit) if bottom_limit is not None else y2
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
    edge_top = _outer_layer(gray, left, right, top, strip.spacing, slope, -1)
    edge_bottom = _outer_layer(gray, left, right, bottom, strip.spacing, slope, 1)
    edge_margin = max(3., .85 * strip.spacing)
    if edge_top is not None:
        top = max(-corner_shift, min(top, edge_top - edge_margin))
    if edge_bottom is not None:
        bottom = min(gray.shape[0] + corner_shift, max(bottom, edge_bottom + edge_margin))
    scale = _sampling_scale(strip.spacing, target_spacing)
    output_width = min(width, round((x2 - x1) * scale))
    output_height = min(32766, round((bottom - top) * scale))
    sx, sy = output_width / native_width, output_height / (bottom - top)
    center = (left + right - 1) / 2
    local = np.array([[sx, 0., -sx * left + (sx - 1) / 2],
                      [-sy * slope, sy, sy * (slope * center - top) + (sy - 1) / 2],
                      [0., 0., 1.]])
    forward = local @ coarse
    prepared = _warp_strip(image, forward, output_width, output_height)
    if len(strip.layers) >= 4:
        row_start, row_end = _rectified_stack_rows(prepared, strip.spacing * sy)
        if edge_top is not None:
            row_start = 0
        if edge_bottom is not None:
            row_end = len(prepared)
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
        'outer_layer_crop_evidence': {'top_row': edge_top, 'bottom_row': edge_bottom},
        'rotation_degrees': strip.angle if tilted else 0.,
        'angle_estimation': {'reliable': consistent, 'selected_source': 'source_strip',
                             'measured_angle_degrees': strip.angle, 'vertical_drift_px': drift,
                             'drift_spread_px': drift_spread, 'varies_along_stack': drift_spread >= .5 * strip.spacing,
                             'angle_mad_degrees': strip.angle_mad, 'supported_tiles': len(strip.layers),
                             'total_tiles': len(strip.tiles), 'agreeing_tilt_tiles': agreeing_tiles,
                             'deskew_applied': tilted},
        'spacing_estimation': {'reliable': not sampling, 'measured_spacing_px': strip.spacing, **sampling},
        'scale_x': sx, 'scale_y': sy, 'target_spacing_px': target_spacing,
        'center_window': {'x1': 0, 'x2': output_width, 'width': output_width,
                          'requested_width': width, 'coordinate_system': 'rectified detection strip'},
        'input_to_detection': forward.tolist(), 'detection_to_input': np.linalg.inv(forward).tolist(),
    }
    return PreparedFrame(prepared, geometry)
