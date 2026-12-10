"""Public API contract and parity with the existing configured pipeline."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from paper_counter import CounterConfig, PaperCounter, PaperDetector, detect_papers
from test_counter import synthetic_papers


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("preset,filename", [("paper_layers_v4", "paper_layers_v4.yaml"),
                                              ("e3_3", "default.yaml")])
def test_preset_and_detection_match_existing_pipeline(preset, filename):
    image, _ = synthetic_papers(count=10)
    before = image.copy()
    config = CounterConfig.from_yaml(ROOT / "configs" / filename)
    detector = PaperDetector(preset=preset)
    assert detector.config.to_dict() == config.to_dict()
    expected = PaperCounter(config).process(image)
    actual = detector.detect(image)
    assert actual.count == expected.count > 0
    assert actual.raw_result.edge_positions == expected.edge_positions
    assert len(actual.tracks) == actual.count
    assert np.array_equal(image, before)
    json.dumps(actual.to_dict(), allow_nan=False)


def test_unicode_path_rotation_and_exports(tmp_path):
    image, _ = synthetic_papers(count=8)
    original = np.rot90(image, -1).copy()
    path = tmp_path / "纸张.png"
    cv2.imencode(".png", original)[1].tofile(path)
    result = detect_papers(path, rotate_ccw=True, output_dir=tmp_path / "result")
    reference = detect_papers(image)
    assert result.count == reference.count > 0
    assert result.original_shape == original.shape
    assert result.detection_shape == image.shape
    for track in result.tracks:
        for point in track["observations"]:
            assert point["input_x"] == original.shape[1] - 1 - point["detection_y"]
            assert point["input_y"] == point["detection_x"]
    assert (tmp_path / "result" / "result_overlay.png").is_file()
    coordinates = json.loads((tmp_path / "result" / "detection_coordinates.json").read_text("utf-8"))
    assert coordinates["count"] == result.count
    assert coordinates["tracks"][0]["observations"][0]["input_x"] == result.tracks[0]["observations"][0]["input_x"]


@pytest.mark.parametrize('vertical_edges', [True, False])
def test_tracks_auto_orientation_matches_manual_on_square_images(vertical_edges):
    image, _ = synthetic_papers(count=8, width=240)
    original = np.rot90(image, -1).copy() if vertical_edges else image.copy()
    before = original.copy()
    auto = detect_papers(original, preset='tracks', orientation='auto')
    manual = detect_papers(original, preset='tracks', rotate_ccw=vertical_edges)
    direction = auto.to_dict()['input_orientation']
    assert direction['applied_ccw_degrees'] == (90 if vertical_edges else 0)
    assert direction['axis_estimation']['reliable']
    assert auto.count == manual.count == 8
    assert auto.tracks == manual.tracks
    np.testing.assert_array_equal(original, before)


def test_tracks_auto_orientation_reports_weak_direction():
    blank = np.full((200, 96), 100, np.uint8)
    result = detect_papers(blank, preset='tracks', orientation='auto')
    direction = result.to_dict()['input_orientation']
    assert direction['applied_ccw_degrees'] == 0
    assert not direction['axis_estimation']['reliable']
    assert result.count == 0
    assert any('direction is uncertain' in warning for warning in result.warnings)


def test_regions_manual_orientation_controls_quarter_turn():
    upright, _ = synthetic_papers(count=8, width=240)
    image = np.rot90(upright, -1).copy()
    detector = PaperDetector(recipe='regions_generic_v1')
    auto = detector.detect(image, orientation='auto')
    keep = detector.detect(image, orientation='keep')
    manual = detector.detect(image, orientation='ccw90')
    assert keep.raw_result.debug_info['geometry_preprocessing']['coarse_rotation_ccw_degrees'] == 0
    assert keep.to_dict()['input_orientation']['applied_ccw_degrees'] == 0
    assert auto.to_dict()['input_orientation']['applied_ccw_degrees'] == 90
    assert manual.to_dict()['input_orientation']['applied_ccw_degrees'] == 90
    assert auto.count == manual.count > 0
    np.testing.assert_allclose([box['input_polygon'] for box in auto.boxes],
                               [box['input_polygon'] for box in manual.boxes])


def test_custom_config_and_invalid_inputs(tmp_path):
    config = CounterConfig.from_yaml(ROOT / "configs" / "default.yaml")
    detector = PaperDetector(config=config)
    assert detector.preset == "custom"
    assert detector.config is not config
    assert PaperDetector(config=ROOT / "configs" / "default.yaml").config == config
    with pytest.raises(ValueError):
        PaperDetector(preset="typo")
    with pytest.raises(TypeError):
        detect_papers(None)
    with pytest.raises(ValueError):
        detect_papers(np.empty((0, 12), np.uint8))
    with pytest.raises(ValueError):
        detect_papers(np.zeros((200, 96), np.float32))
    with pytest.raises(FileNotFoundError):
        detect_papers(tmp_path / "missing.png")
    with pytest.raises(TypeError):
        detector.detect(np.zeros((200, 96), np.uint8), rotate_ccw=90)
    with pytest.raises(ValueError, match='orientation'):
        detector.detect(np.zeros((200, 96), np.uint8), orientation='sideways')
    with pytest.raises(ValueError, match='Choose orientation'):
        detector.detect(np.zeros((200, 96), np.uint8), orientation='auto', rotate_ccw=True)
