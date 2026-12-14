"""Verify that a reused detector measures every frame on its own."""

import numpy as np

from paper_regions_counter import RegionsDetector


def paper_frame(count):
    rows = np.arange(1240, dtype=float)
    centers = 8 * np.arange(2, count + 2)
    faces = np.exp(-.5 * ((rows[:, None] - centers) / 1.55)**2)
    gray = np.rint(24 + 162 * faces.sum(axis=1)).astype(np.uint8)
    return np.repeat(gray[:, None], 225, axis=1)


def test_reused_detector_returns_each_frames_own_count_and_boxes():
    detector = RegionsDetector()
    for count in (150, 148, 0, 150):
        result = detector.detect(paper_frame(count))
        assert result.count == len(result.boxes) == count


def test_retake_overexposure_and_resume_with_new_count():
    detector = RegionsDetector()
    glare = np.zeros((230, 2400), np.uint8)
    glare[:, 420:1740] = 255
    assert detector.detect(paper_frame(150)).usable_count == 150
    result = detector.detect(glare)
    assert result.status == 'insufficient_evidence'
    assert result.usable_count is None and result.count == len(result.boxes) == 0
    assert detector.detect(paper_frame(148)).usable_count == 148
