"""Keep desktop explanations and single-image exports at the UI boundary."""

from pathlib import Path
import re

import cv2
import numpy as np
import pytest

pytest.importorskip('PyQt5.QtCore')

from paper_counter.gui.messages import diagnostic_text
from paper_counter.gui.tasks import ImageResult, RunSettings, save_result_image


def test_review_details_explain_score_and_translate_detector_warnings():
    warnings = (
        'Boxes count explicit image structures; legacy edge-count ground truth is not automatically compatible.',
        '2 candidate lobe observations were not selected; this is not a missing-sheet count.',
    )
    record = ImageResult(Path('样图.bmp'), RunSettings('regions_generic_v1'), 0.2, 'review_required',
                         count=20, confidence=0.609, warnings=warnings, applied_rotation=90)
    details = diagnostic_text(record)
    assert '检测参考分 60.9 / 100' in details
    assert '对照原图确认' in details
    assert '2 处候选亮纹' in details
    assert not re.search('[A-Za-z]', details)
    assert record.warnings == warnings


def test_single_image_save_writes_only_the_selected_png(tmp_path):
    cached = tmp_path / 'cached'
    cached.mkdir()
    overlay = cached / 'result_overlay.png'
    overlay.write_bytes(cv2.imencode('.png', np.zeros((32, 32), np.uint8))[1].tobytes())
    (cached / 'debug_info.json').write_text('{}', encoding='utf-8')
    destination = tmp_path / 'export'
    destination.mkdir()

    target = destination / '样图_检测结果.png'
    save_result_image(overlay, target)

    assert list(destination.iterdir()) == [target]
    assert target.read_bytes() == overlay.read_bytes()
