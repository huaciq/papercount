"""Locate a continuous band of repeated film stripes in the source image."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from ...contracts import PreparedFrame
from ...paper_geometry import estimate_quarter_turn, measure_spacing
from ...preprocessing import to_gray


@dataclass(frozen=True)
class FilmBand:
    bounds: tuple[int, int, int, int]
    spacing: float
    centerline: np.ndarray
    dark_stripes: bool
    response: float
    support: float
    bright_field_limits: np.ndarray | None


def _longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not edges.size:
        return 0, 0
    starts, stops = edges[::2], edges[1::2]
    index = np.argmax(stops - starts)
    return int(starts[index]), int(stops[index])


def _film_spacing(gray):
    spacing, details = measure_spacing(np.rot90(gray))
    if spacing is not None:
        return spacing
    # Glare may hide most views. Four agreeing views may size the search,
    # which still requires repeat contrast across the selected band.
    periods = np.asarray(details['view_periods'])
    if len(periods) >= 4:
        median = float(np.median(periods))
        agreeing = np.count_nonzero(abs(periods - median) <= 0.2 * median)
        if agreeing >= max(4, 0.6 * len(periods)):
            return median
    raise ValueError('Film band requires a visible, repeated stripe spacing')


def _strongest_band(response, step):
    """Trace a smooth band across the film using the response in each window."""
    rows = np.arange(response.shape[0])
    scale = max(2.0, np.percentile(response, 90))
    score = np.minimum(response / scale, 1.6)
    # Prefer interior samples when multiple rows have similar support.
    score -= 0.2 * ((2 * (rows[:, None] + 0.5) / len(rows)) - 1) ** 2
    jump = max(3, round(1.5 * step))
    shifts = np.arange(-jump, jump + 1)
    previous_rows = rows[:, None] + shifts
    valid = (previous_rows >= 0) & (previous_rows < len(rows))
    indices = np.clip(previous_rows, 0, len(rows) - 1)
    movement_cost = 0.42 * (shifts / step) ** 2
    history = []
    total = score[:, 0]
    for window in score.T[1:]:
        alternatives = np.where(valid, total[indices] - movement_cost, -np.inf)
        best = alternatives.argmax(axis=1)
        history.append(indices[rows, best])
        total = window + alternatives[rows, best]
    path = np.empty(score.shape[1], dtype=int)
    path[-1] = total.argmax()
    for index in range(len(history) - 1, -1, -1):
        path[index] = history[index][path[index + 1]]
    return gaussian_filter1d(path.astype(float), 1.15)


def _bright_field_limits(sample, bright, kernel, path, left, right, row_pitch):
    """Fit the lateral film edges from the bright field outside the selected band."""
    bright_mask = (sample > 0.68 * bright).astype(np.uint8)
    connected = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    spans = np.array([_longest_run(row) for row in connected])
    usable = spans[:, 1] - spans[:, 0] > 0.77 * (right - left)
    rows = np.arange(len(spans))
    edges = []
    for side, center, nominal in ((0, path[0], left), (1, path[-1], right)):
        selected = usable & (abs(rows - center) > 2.4 * row_pitch)
        if np.count_nonzero(selected) < 8:
            selected = usable
        if np.count_nonzero(selected) < 8:
            edges.append(np.full(len(rows), nominal, dtype=float))
            continue
        y, x = rows[selected], spans[selected, side]
        fit = np.polyfit(y, x, 1)
        residual = x - np.polyval(fit, y)
        deviation = abs(residual - np.median(residual))
        inliers = deviation <= max(1.0, 3.8 * np.median(deviation))
        fit = np.polyfit(y[inliers], x[inliers], 1)
        edges.append(np.polyval(fit, rows))
    return np.column_stack(edges)


def locate_film_band(gray):
    """Return the native-scale bounding crop in an image with vertical stripes."""
    height, width = gray.shape
    if height < 16:
        raise ValueError('Film band requires at least 16 image rows')
    spacing = _film_spacing(gray)

    scale = min(1.0, max(1250 / max(gray.shape), 5 / spacing))
    sample = cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    sample = sample.astype(np.float32) * (255.0 / np.iinfo(gray.dtype).max)
    scale_x, scale_y = sample.shape[1] / width, sample.shape[0] / height
    pitch = spacing * scale_x
    bright = np.percentile(sample, 99)
    kernel = np.ones((1, max(3, round(1.6 * pitch) | 1)), np.uint8)
    foreground = (sample > max(8, 0.115 * bright)).astype(np.uint8)
    joined = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    spans = np.array([_longest_run(row) for row in joined])
    usable = spans[:, 1] - spans[:, 0] >= 7 * pitch
    if np.mean(usable) < 0.05:
        raise ValueError('Film band has insufficient continuous foreground')
    left = int(np.percentile(spans[usable, 0], 15))
    right = int(np.percentile(spans[usable, 1], 85))

    # In the overexposed captures the film appears as dark bars in a bright field.
    dark_stripes = bool(np.mean(sample[joined > 0] > 0.84 * bright) > 0.5)
    if dark_stripes:
        bright_columns = np.mean(sample > 0.68 * bright, axis=0) > 0.34
        connected = cv2.morphologyEx(bright_columns[None, :].astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        core_left, core_right = _longest_run(connected[0])
        if core_right - core_left >= 0.9 * (right - left):
            left, right = core_left, core_right

    step = max(4, round(0.95 * pitch))
    window_width = round(2.5 * pitch)
    columns = np.unique(np.r_[np.arange(left, right - 1, step), right - 1])
    smoothed = gaussian_filter1d(sample, 0.12 * pitch, axis=1)
    half_lag, full_lag = round(0.5 * pitch), round(pitch)
    evidence = []
    for column in columns:
        start = int(np.clip(column - window_width // 2, left, right - window_width))
        window = smoothed[:, start:start + window_width]
        half_cycle = np.mean(abs(window[:, half_lag:] - window[:, :-half_lag]), axis=1)
        full_cycle = np.mean(abs(window[:, full_lag:] - window[:, :-full_lag]), axis=1)
        # Repeated bars differ at half a cycle and resemble one another after a full cycle.
        evidence.append(np.maximum(0, half_cycle - 0.8 * full_cycle))
    response = gaussian_filter(np.column_stack(evidence), (max(1, 0.43 * spacing * scale_y), 0.6))
    within_film = (columns + 0.55 * pitch >= spans[:, :1]) & (columns - 0.55 * pitch < spans[:, 1:])
    response *= np.where(within_film, 1.0, 0.05)
    path = _strongest_band(response, step)
    path_rows = np.rint(path).astype(int)
    strength = response[path_rows, np.arange(len(columns))]
    contrast = float(np.median(strength))
    support = float(np.mean(strength >= max(6.0, 0.4 * contrast)))
    if contrast < 6 or support < 0.6:
        raise ValueError('Film band has insufficient repeat contrast across the film')

    # Grow from the selected row within each window and take the bounding rectangle.
    row_pitch = spacing * scale_y
    limits = []
    for column, row in enumerate(path_rows):
        signal = response[:, column]
        floor = np.percentile(signal, 15)
        threshold = floor + 0.35 * (signal[row] - floor)
        weak = np.flatnonzero(signal < threshold)
        split = np.searchsorted(weak, row)
        upper = weak[split - 1] + 1 if split else 0
        lower = weak[split] if split < len(weak) else len(signal)
        limits.append((np.clip(upper, row - 3.8 * row_pitch, row - row_pitch),
                       np.clip(lower, row + row_pitch + 1, row + 3.8 * row_pitch + 1)))
    upper_limits, lower_limits = zip(*limits)
    top, bottom = min(upper_limits), max(lower_limits)
    bounds = (
        max(0, int(np.floor((left - 0.45 * pitch) / scale_x))),
        max(0, int(np.floor((top - 0.95 * row_pitch) / scale_y))),
        min(width, int(np.ceil((right + 0.18 * pitch) / scale_x))),
        min(height, int(np.ceil((bottom + 0.95 * row_pitch) / scale_y))),
    )
    centerline = np.column_stack(((columns + 0.5) / scale_x - 0.5, (path + 0.5) / scale_y - 0.5))
    field_limits = None
    if dark_stripes:
        edges = _bright_field_limits(sample, bright, kernel, path, left, right, row_pitch)
        native_rows = (np.arange(bounds[1], bounds[3]) + 0.5) * scale_y - 0.5
        sample_rows = np.arange(sample.shape[0])
        field_limits = np.column_stack([
            np.interp(native_rows, sample_rows, edge) / scale_x for edge in edges.T
        ])
    return FilmBand(bounds, spacing, centerline, dark_stripes, contrast, support, field_limits)


def prepare_film_image(image, target_spacing, smoothing_ratio, *, auto_quarter_turn=True):
    gray = to_gray(image)
    axis_turn, axis_info = estimate_quarter_turn(gray) if auto_quarter_turn else (0, {'enabled': False})
    oriented = image
    input_to_camera = np.eye(3)
    if not axis_turn:
        oriented = np.rot90(image, -1)
        gray = np.rot90(gray, -1)
        input_to_camera = np.array([[0., -1., image.shape[0] - 1], [1., 0., 0.], [0., 0., 1.]])
    band = locate_film_band(gray)
    x1, y1, x2, y2 = band.bounds
    crop = oriented[y1:y2, x1:x2].copy()
    strip = gray[y1:y2, x1:x2]
    if band.dark_stripes:
        strip = np.iinfo(strip.dtype).max - strip
        columns = np.arange(x1, x2) + 0.5
        left, right = band.bright_field_limits.T
        strip[(columns < left[:, None]) | (columns >= right[:, None])] = 0
    strip = gaussian_filter1d(strip, band.spacing * smoothing_ratio, axis=1)
    rotated = np.rot90(strip)
    out_height = round(rotated.shape[0] * target_spacing / band.spacing)
    interpolation = cv2.INTER_AREA if out_height <= rotated.shape[0] else cv2.INTER_LINEAR
    prepared = cv2.resize(rotated, (rotated.shape[1], out_height), interpolation=interpolation)

    # Rotate the crop so that its stripes repeat along the detector's Y axis.
    crop_rotation = np.array([[0., 1., -y1], [-1., 0., x2 - 1], [0., 0., 1.]])
    scale = out_height / rotated.shape[0]
    resize = np.array([[1., 0., 0.], [0., scale, (scale - 1) / 2], [0., 0., 1.]])
    forward = resize @ crop_rotation @ input_to_camera
    camera_to_input = input_to_camera[:2, :2].T
    offset = -camera_to_input @ input_to_camera[:2, 2]
    centerline = band.centerline @ camera_to_input.T + offset
    height = image.shape[0]
    input_bounds = band.bounds if axis_turn else (y1, height - x2, y2, height - x1)
    geometry = {
        'enabled': True,
        'applied': True,
        'input_shape': list(image.shape),
        'output_shape': list(prepared.shape),
        'input_to_detection': forward.tolist(),
        'detection_to_input': np.linalg.inv(forward).tolist(),
        'axis_estimation': axis_info,
        'film_band': {
            'coordinate_system': 'pipeline input; x2/y2 exclusive',
            'crop_xyxy': list(input_bounds),
            'centerline_xy': centerline.tolist(),
            'native_crop_shape': list(crop.shape),
            'native_stripe_spacing_px': band.spacing,
            'prepared_stripe_spacing_px': band.spacing * scale,
            'stripe_polarity': 'dark' if band.dark_stripes else 'bright',
            'background_mask_applied': band.dark_stripes,
            'smoothing_sigma_native_px': band.spacing * smoothing_ratio,
            'median_repeat_contrast': band.response,
            'supported_window_fraction': band.support,
        },
    }
    return PreparedFrame(prepared, geometry), crop
