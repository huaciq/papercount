"""Regression coverage for single-frame dark-field camera scans."""
import json

import cv2
import numpy as np
import pytest

from paper_counter import PaperDetector
from paper_counter.pipelines.regions_generic.native_profiles import measure_profiles


def camera_frame(count, seed=0, *, shift=0., gain=1., seam=True):
    height, length = 270, 2400
    across = np.arange(height)[:, None] - height / 2
    data = np.full((height, length), 3.)
    # The isolated end sheets are dimmer. Interior slopes vary across the stack.
    for i in range(count):
        if i in (16, 17):
            continue
        pos = 730 + i * 9
        if i == 0:
            pos -= 250
        if i == count - 1:
            pos += 470
        center = pos + .056 * np.sin(i * .11) * across + shift
        strength = 108 if i in (0, count-1) else 239
        offsets = np.arange(pos-24, pos+24)
        data[:, offsets] += strength * np.exp(-.5 * ((offsets - center) / 1.68) ** 2)

    # Two touching faces with a seam visible only at the sides, or one
    # uninterrupted wide face with no evidence of a second sheet.
    center = 730 + 16.5 * 9 + .056 * np.sin(16.5 * .11) * across + shift
    x = np.arange(length)[None, :]
    data += 224 * np.exp(-.5 * ((x - center) / 4.35) ** 6)
    if seam:
        data -= 120 * (abs(across) > 75) * np.exp(-.5 * ((x - center) / .83) ** 2)
    # An unrelated specular spot outside the stack must never add a sheet.
    data += 210 * (abs(across) < 13) * np.exp(-.5 * ((x - 430.) / 1.3) ** 2)
    noise = np.random.default_rng(seed).normal(0, 2., data.shape)
    return np.clip(np.rint(data * gain + noise), 0, 255).astype(np.uint8)


def test_independent_camera_frames_and_partial_seam():
    detector = PaperDetector(recipe='regions_generic_v1')
    for seed, (count, shift, gain) in enumerate(((60, 0., 1.), (58, .35, 1.03),
                                                (54, -.4, .96), (60, .2, .97))):
        frame = camera_frame(count, seed, shift=shift, gain=gain)
        result = detector.detect(frame, orientation='auto')
        debug = result.raw_result.debug_info
        assert debug['geometry_preprocessing']['geometry_method'] == 'native_station_alignment'
        assert result.count == len(result.instances) == len(result.boxes) == count
        assert debug['stage_counts']['raw_profile_bands'] == count - 1
        assert debug['count_breakdown']['thickness_inferred'] == 2
        assert len([b for b in result.boxes if b['thickness_inferred']]) == 2
        assert all(b['detection_xyxy'][3] <= c['detection_xyxy'][1]
                   for b, c in zip(result.boxes, result.boxes[1:]))
        centers = [np.mean(b['input_polygon'], axis=0)[0] for b in result.boxes]
        assert min(centers) == pytest.approx(480, abs=2)
        assert max(centers) == pytest.approx(730 + (count-1)*9 + 470, abs=2)


def test_broad_body_without_seam_and_empty_gaps_do_not_create_boxes():
    detector = PaperDetector(recipe='regions_generic_v1')
    for seed in (1, 2):
        result = detector.detect(camera_frame(60, seed, seam=False))
        assert result.count == 59
        assert not any(b['thickness_inferred'] for b in result.boxes)


def test_manual_and_auto_orientation_map_to_identical_camera_outlines(tmp_path):
    detector = PaperDetector(recipe='regions_generic_v1')
    frame = camera_frame(60)
    auto = detector.detect(frame, orientation='auto', output_dir=tmp_path)
    rotated = detector.detect(frame.astype(np.uint16) * 257, orientation='ccw90')
    upright = detector.detect(np.rot90(frame), orientation='keep')
    assert auto.count == rotated.count == upright.count == 60
    assert (tmp_path / 'result_overlay.png').is_file()
    saved = json.loads((tmp_path / 'detection_boxes.json').read_text(encoding='utf-8'))
    json.dumps(auto.to_dict(), allow_nan=False)
    for a, b, c, d in zip(auto.boxes, rotated.boxes, upright.boxes, saved['boxes']):
        expected = np.asarray(a['input_outline'])
        np.testing.assert_allclose(expected, b['input_outline'], atol=.1)
        np.testing.assert_allclose(expected, d['input_outline'])
        x, y = np.asarray(c['input_outline']).T
        np.testing.assert_allclose(expected, np.column_stack((frame.shape[1]-y, x)))
        assert np.all(expected >= 0) and np.all(expected <= frame.shape[::-1])


def test_unsupported_profiles_defer_to_generic_preparation():
    assert measure_profiles(np.zeros((270, 2400), np.uint8)) is None
    assert measure_profiles(np.full((270, 2400), 255, np.uint8)) is None
    assert measure_profiles(camera_frame(60)[:90]) is None


def test_sampling_phase_does_not_hide_an_eight_pixel_period():
    detector = PaperDetector(recipe='regions_generic_v1')
    for phase in (0, 2, 4, 6):
        image = np.zeros((225, 2400), dtype=np.uint8)
        for x in 640 + phase + 8 * np.arange(96):
            image[:, x:x+4] = 240
        result = detector.detect(image)
        assert result.count == 96
        assert result.raw_result.debug_info['geometry_preprocessing']['geometry_method'] == 'native_station_alignment'


def dense_scan(pitch, strength, slope, shift, seed, seam):
    """Both flanks can be much brighter than one detached, tilted edge."""
    height, length = 225, 2200
    across = np.arange(height)[:, None] - height // 2
    coord = np.arange(length)[None, :] - slope * across - shift
    image = np.full((height, length), 2.)
    for j in range(64):
        if j in (24, 25):
            continue
        center = 660 + j * pitch
        if j == 0:
            center -= 110
        if j == 63:
            center += 180
        x = np.arange(center-55, center+56)
        level = 22 if j == 0 else (220 if j < 5 else strength)
        image[:, x] += level * np.exp(-.5 * ((coord[:, x]-center)/1.12)**2)
    distance = coord - 660 - 24.5 * pitch
    image += strength * np.exp(-.5 * (distance/3.3)**6)
    if seam:
        image -= (abs(across) > 58) * .52 * strength * np.exp(-.5 * (distance/.72)**2)
    image += np.random.default_rng(seed).normal(0, 1.6, size=image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


@pytest.mark.parametrize('pitch,strength', [(6, 127), (7, 211)])
def test_dense_tilted_contacts_need_real_structure(pitch, strength):
    detector = PaperDetector(recipe='regions_generic_v1')
    for seed, (slope, shift) in enumerate(((.23, 0.), (-.21, .33), (.12, -.4), (0., 0.))):
        for seam in (True, False):
            image = dense_scan(pitch, strength, slope, shift, seed, seam)
            result = detector.detect(image, orientation='auto')
            assert result.usable_count == len(result.boxes) == (64 if seam else 63)
            assert all(b['detection_xyxy'][3] <= c['detection_xyxy'][1]
                       for b, c in zip(result.boxes, result.boxes[1:]))
            centers = np.array([np.mean(b['input_polygon'], axis=0)[0] for b in result.boxes])
            assert min(centers) == pytest.approx(550., abs=2)
            assert (abs(centers - (660 + 24.5 * pitch)) < 5).sum() == (2 if seam else 1)
            assert all('contact_score' in b['evidence'] for b in result.boxes)


@pytest.mark.parametrize('slope', [0., .06, .11])
def test_sharpening_rims_on_a_white_face_need_a_real_notch(slope):
    detector = PaperDetector(recipe='regions_generic_v1')
    image = np.zeros((225, 2000), np.float32)
    for j in range(64):
        x = 520 + j * 7 + 5 * (j > 23)
        image[:, x:x+4] = 250
    center = 520 + 23 * 7 + 3
    image[:, center-3:center+3] = 255
    noise = np.random.default_rng(3).normal(0, 1.2, image.shape)
    # Same width and brightness, but the second sample has a hairline
    # seam visible across just part of the aperture.
    for seam in (False, True):
        if seam:
            image[:70, center] = 54
        tilted = cv2.warpAffine(image, np.float32([[1, slope, 0], [0, 1, 0]]), image.shape[::-1])
        frame = np.clip(np.rint(cv2.GaussianBlur(tilted, (5, 1), .45) + noise), 0, 255).astype(np.uint8)
        result = detector.detect(frame, orientation='auto')
        centers = np.array([np.mean(b['input_polygon'], axis=0)[0] for b in result.boxes])
        assert result.usable_count == (65 if seam else 64)
        assert (abs(centers - (center + slope * 112)) < 4).sum() == (2 if seam else 1)
        assert sum(b['thickness_inferred'] for b in result.boxes) == (2 if seam else 0)


def test_weak_reflection_beside_a_thin_edge_does_not_split_the_paper():
    detector = PaperDetector(recipe='regions_generic_v1')
    image = np.zeros((225, 2000), np.float32)
    for j in range(64):
        x = 520 + j * 8 + 5 * (j >= 23)
        image[:, x:x+4] = 248
    x = 520 + 23 * 8 + 5
    image[:, x:x+4] = [235, 235, 235, 0]
    for rows, count in ((150, 64), (160, 64), (225, 65)):
        # A separate, continuous dim crest must still be counted.
        image[:rows, x-4:x-2] = 65
        frame = cv2.GaussianBlur(image, (5, 1), .6).round().astype(np.uint8)
        result = detector.detect(frame, orientation='auto')
        assert result.usable_count == count
        assert not any(b['thickness_inferred'] for b in result.boxes)


def test_overexposed_frame_cannot_report_an_empty_stack_or_reuse_a_count(tmp_path):
    detector = PaperDetector(recipe='regions_generic_v1')
    image = np.zeros((225, 2400), np.uint8)
    image[:, 520:1600] = 255
    image[:, 520:1600:64] = 212
    rejected = detector.detect(image, orientation='auto', output_dir=tmp_path)
    assert rejected.status == 'insufficient_evidence'
    assert rejected.count == 0 and not rejected.boxes
    assert rejected.usable_count is None
    assert rejected.raw_result.debug_info['region_detection']['overexposed']
    assert (tmp_path / 'result_overlay.png').is_file()
    json.dumps(rejected.to_dict(), allow_nan=False)
    # The same saturated whites are usable when the seams remain visible.
    image[:, 520:1600] = 255
    image[:, 520:1600:8] = 0
    image[:, 521:1600:8] = 0
    assert detector.detect(image, orientation='auto').usable_count == 135
    assert detector.detect(camera_frame(54)).usable_count == 54


@pytest.mark.parametrize("dark_strips,keep", [((), False), ((0,), False), ((0, 2), True)])
def test_review_native_split_on_original_scan(dark_strips, keep):
    from types import SimpleNamespace
    from paper_counter.pipelines.regions_generic.scan_regions import _review_splits, STEP

    scan = np.full((STEP * 21, 40), 5, dtype=np.uint8)
    scan[:, 15:24] = 220
    for strip in dark_strips:
        scan[strip * 7 * STEP:(strip + 1) * 7 * STEP, 19] = 120
    p = SimpleNamespace(start=9, stations=np.arange(21) * STEP + STEP // 2,
                        mapping=np.tile(np.arange(21), (21, 1)), pitch=12.,
                        peaks=[10], cuts=[0, 20])
    sections = SimpleNamespace(split=np.array([True]), seam=[10.5], support=[.022])
    reviews = _review_splits(scan, p, sections)
    assert reviews[0]['kept'] is keep
    assert bool(sections.split[0]) is keep


def test_review_tolerates_residual_tilt_inside_search_window():
    from paper_counter.split_validation import has_gray_seam

    signals = np.full((3, 21), 200.)
    signals[0, [7, 9]] = 80
    assert not has_gray_seam(signals, 10, 14)  # Two dips on one strip
    signals[2, 14] = 80
    assert not has_gray_seam(signals, 10, 14)  # Outside the three-pixel radius
    signals[2, 14] = 200
    signals[2, 13] = 80
    assert has_gray_seam(signals, 10, 14)  # Opposite sides, center strip obscured
