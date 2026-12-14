from threading import Event
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

QtW = pytest.importorskip('PyQt5.QtWidgets')
from PyQt5.QtTest import QTest

from paper_counter.gui import replay
from paper_counter.gui.tasks import RunSettings


@pytest.fixture(scope='module')
def app():
    return QtW.QApplication.instance() or QtW.QApplication(['replay-test', '-platform', 'offscreen'])


def make_frames(folder, indexed_counts):
    paths = []
    for index, count in indexed_counts:
        path = folder / f'frame_{index}.bmp'
        cv2.imencode('.bmp', np.full((18, 36), count, np.uint8))[1].tofile(path)
        paths.append(path)
    return paths


def until(condition, seconds=5):
    deadline = monotonic() + seconds
    while not condition() and monotonic() < deadline:
        QTest.qWait(15)
    assert condition()


def install_detector(monkeypatch, begin=None, release=None):
    def detect(frame, **options):
        if begin is not None:
            begin.set()
            assert release.wait(5)
        return SimpleNamespace(count=int(frame[0, 0]), status='ok', boxes=[], tracks=[], films=[])
    monkeypatch.setattr(replay, 'PaperDetector', lambda **options: SimpleNamespace(detect=detect))


def test_compare_replays_every_frame_in_natural_order_with_its_own_count(app, tmp_path, monkeypatch):
    install_detector(monkeypatch)
    paths = make_frames(tmp_path, [(11, 148), (9, 0), (2, 151), (10, 151), (1, 150)])
    dialog = replay.ReplayDialog(RunSettings('regions_generic_v1'), paths)
    dialog.mode.setCurrentIndex(1)
    dialog.fps.setValue(30)
    dialog.start.click()
    until(dialog.start.isEnabled)
    assert [frame.path.stem for frame in dialog._frames] == ['frame_1', 'frame_2', 'frame_9', 'frame_10', 'frame_11']
    assert [frame.result.count for frame in dialog._frames] == [150, 151, 0, 151, 148]
    assert dialog.table.columnCount() == 6
    assert [dialog.table.item(row, 4).text() for row in range(5)] == ['150', '151', '0', '151', '148']
    assert dialog.latest.text().endswith('148')

    dialog.first.setValue(2)
    dialog.last.setValue(3)
    dialog.start.click()
    until(dialog.start.isEnabled)
    assert [frame.result.count for frame in dialog._frames if frame.result] == [151, 0]
    assert dialog.latest.text().endswith('  0')
    dialog.close()


def test_overexposed_replay_frame_shows_recapture_instead_of_zero(app, tmp_path):
    path = tmp_path / 'glare.bmp'
    frame = np.zeros((225, 2400), np.uint8)
    frame[:, 530:1610] = 255
    cv2.imencode('.bmp', frame)[1].tofile(path)
    dialog = replay.ReplayDialog(RunSettings('regions_generic_v1'), [path])
    dialog.start.click()
    until(dialog.start.isEnabled)
    assert dialog._frames[0].result.count is None
    assert dialog.table.item(0, 3).text() == '过曝重拍'
    assert dialog.table.item(0, 4).text() == '—'
    assert '过曝' in dialog.latest.text()
    dialog.close()


def test_production_skips_while_busy_and_displays_the_next_processed_frame(app, tmp_path, monkeypatch):
    entered, release = Event(), Event()
    install_detector(monkeypatch, entered, release)
    paths = make_frames(tmp_path, [(index, 151 if index <= 4 else 148) for index in range(1, 9)])
    dialog = replay.ReplayDialog(RunSettings('regions_generic_v1'), paths)
    dialog.fps.setValue(5)
    dialog.start.click()
    try:
        until(entered.is_set)
        until(lambda: dialog._frames[1].state == '忙时跳过')
        dialog._timer.setInterval(10000)
    finally:
        release.set()
    until(lambda: dialog._frames[0].result is not None)
    for row in (2, 3):
        dialog._send_frame()
        until(lambda: dialog._frames[row].result is not None)
    assert dialog.latest.text().endswith('151')

    entered.clear()
    release.clear()
    dialog._send_frame()
    try:
        until(entered.is_set)
        dialog._send_frame()
        assert dialog._frames[5].state == '忙时跳过'
        assert dialog.table.item(5, 4).text() == '—'
    finally:
        release.set()
    until(lambda: dialog._frames[4].result is not None)
    assert dialog.latest.text().endswith('148')
    for row in (6, 7):
        dialog._send_frame()
        until(lambda: dialog._frames[row].result is not None)
    until(dialog.start.isEnabled)
    assert dialog._frames[1].result is None
    assert [frame.result.count for frame in dialog._frames if frame.result] == [151, 151, 151, 148, 148, 148]
    assert dialog._skipped == 2
    dialog.close()


def test_stop_finishes_inflight_frame_and_cancels_waiting_rows(app, tmp_path, monkeypatch):
    entered, release = Event(), Event()
    install_detector(monkeypatch, entered, release)
    paths = make_frames(tmp_path, [(i, 150) for i in range(1, 8)])
    dialog = replay.ReplayDialog(RunSettings('regions_generic_v1'), paths)
    dialog.fps.setValue(5)
    dialog.mode.setCurrentIndex(1)
    dialog.start.click()
    try:
        until(entered.is_set)
        until(lambda: dialog._frames[1].state == '排队中')
        dialog.stop.click()
        assert dialog._frames[1].state == '已取消'
    finally:
        release.set()
    until(dialog.start.isEnabled)
    assert sum(frame.result is not None for frame in dialog._frames) == 1
    assert dialog.summary.text().startswith('已停止')
    dialog.close()
