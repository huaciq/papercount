"""Timed camera replay using the original frames in a folder."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

from PyQt5 import QtCore, QtWidgets as QtW

from ..api import PaperDetector
from ..preprocessing import read_image
from .messages import STATUS_HELP, error_text
from .preview import ImageView, PreviewJob
from .tasks import (DIRECTION_NAMES, STATUS_NAMES, ImageResult, RunSettings, discover_images,
                    display_measurement, original_marks)


def _capture_order(path: Path):
    return tuple(int(part) if part.isascii() and part.isdigit() else part.casefold()
                 for part in re.split(r'([0-9]+)', path.name))


@dataclass
class ReplayFrame:
    path: Path
    state: str = '未送帧'
    sent_ms: int | None = None
    result: ImageResult | None = None


class FrameJob(QtCore.QThread):
    def __init__(self, path, detector, settings, parent=None):
        super().__init__(parent)
        self.path = path
        self.detector = detector
        self.settings = settings
        self.result = None

    def run(self):
        started = perf_counter()
        try:
            frame = read_image(self.path)
            started = perf_counter()
            result = self.detector.detect(frame, orientation=self.settings.orientation)
            elapsed = perf_counter() - started
            status, count = display_measurement(result)
            self.result = ImageResult(self.path, self.settings, elapsed, status,
                                      count, marks=original_marks(result))
        except Exception as error:
            self.result = ImageResult(self.path, self.settings, perf_counter() - started,
                                      'error', error=str(error))


class ReplayDialog(QtW.QDialog):
    def __init__(self, settings: RunSettings, paths=(), initial_folder='', parent=None):
        super().__init__(parent)
        self.setWindowTitle('相机回放')
        self.setObjectName('workspace')
        self.resize(1160, 710)
        self.setMinimumSize(840, 520)
        self.settings = settings
        self._folder = initial_folder
        self._frames: list[ReplayFrame] = []
        self._pending = deque()
        self._job = None
        self._running = False
        self._close_pending = False
        self._last_preview = None
        self._loading = set()
        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.timeout.connect(self._send_frame)
        self._build()
        self.set_source(paths, '当前图片队列' if paths else '请选择原图文件夹')

    def _build(self):
        layout = QtW.QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        heading = QtW.QLabel(f'{self.settings.label} · {DIRECTION_NAMES[self.settings.orientation]}')
        heading.setObjectName('sectionTitle')
        layout.addWidget(heading)

        source_row = QtW.QHBoxLayout()
        self.choose_folder = QtW.QPushButton('选择文件夹')
        self.choose_folder.clicked.connect(self._open_folder)
        self.source = QtW.QLineEdit()
        self.source.setReadOnly(True)
        source_row.addWidget(self.choose_folder)
        source_row.addWidget(self.source, 1)
        layout.addLayout(source_row)

        settings_row = QtW.QHBoxLayout()
        self.first = QtW.QSpinBox()
        self.last = QtW.QSpinBox()
        self.first.valueChanged.connect(self.last.setMinimum)
        self.fps = QtW.QSpinBox()
        self.fps.setRange(1, 30)
        self.fps.setValue(5)
        self.fps.setSuffix(' 帧/秒')
        self.mode = QtW.QComboBox()
        self.mode.addItem('生产模拟 · 忙时跳过', True)
        self.mode.addItem('逐帧对比 · 全部保留', False)
        self.mode.setToolTip('生产模拟在检测忙时跳过新帧。逐帧对比按顺序检测每张原图。')
        self.start = QtW.QPushButton('开始回放')
        self.start.setProperty('role', 'primary')
        self.start.clicked.connect(self._start)
        self.stop = QtW.QPushButton('停止')
        self.stop.clicked.connect(self._stop)
        self.stop.setToolTip('完成当前正在检测的一帧后停止。')
        for widget in (QtW.QLabel('从第'), self.first, QtW.QLabel('帧到第'), self.last,
                       QtW.QLabel('帧'), self.fps, self.mode, self.start, self.stop):
            settings_row.addWidget(widget)
        settings_row.addStretch()
        layout.addLayout(settings_row)

        metrics = QtW.QHBoxLayout()
        metrics.setSpacing(14)
        self.latest = QtW.QLabel('最新单帧  —')
        self.latest.setObjectName('countValue')
        self.summary = QtW.QLabel()
        self.summary.setObjectName('muted')
        self.summary.setWordWrap(True)
        metrics.addWidget(self.latest)
        metrics.addWidget(self.summary, 1)
        layout.addLayout(metrics)

        body = QtW.QSplitter()
        self.table = QtW.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['帧', '文件', '送帧', '状态', '单帧计数', '耗时'])
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QtW.QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QtW.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtW.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QtW.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QtW.QHeaderView.Stretch)
        self.table.currentCellChanged.connect(self._show_selected)
        body.addWidget(self.table)

        preview_panel = QtW.QWidget()
        preview_layout = QtW.QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.view = ImageView('选中一帧查看原图和检测框')
        self.view.setToolTip('滚轮缩放，左键拖动，双击适应窗口。')
        self.follow = QtW.QCheckBox('跟随最新')
        self.follow.setChecked(True)
        self.show_boxes = QtW.QCheckBox('显示框')
        self.show_boxes.setChecked(True)
        self.show_boxes.toggled.connect(self.view.set_marks_visible)
        numbers = QtW.QCheckBox('标注编号')
        numbers.toggled.connect(self.view.set_numbers)
        focus = QtW.QPushButton('定位检测区')
        focus.clicked.connect(self._focus_selected)
        preview_tools = QtW.QHBoxLayout()
        preview_tools.addWidget(QtW.QLabel('画框预览'))
        preview_tools.addStretch()
        for widget in (self.follow, self.show_boxes, numbers, focus):
            preview_tools.addWidget(widget)
        preview_layout.addLayout(preview_tools)
        preview_layout.addWidget(self.view, 1)
        body.addWidget(preview_panel)
        body.setSizes([660, 475])
        layout.addWidget(body, 1)

    def set_source(self, paths, label):
        self.source.setText(label)
        self.source.setToolTip(label)
        self._last_preview = None
        self._frames = [ReplayFrame(path) for path in sorted(paths, key=_capture_order)]
        self.first.setRange(1, len(self._frames) or 1)
        self.first.setValue(1)
        self.last.setRange(1, len(self._frames) or 1)
        self.last.setValue(len(self._frames) or 1)
        self.latest.setText('最新单帧  —')
        self.summary.setText(f'{len(self._frames)} 帧')
        self._fill_table()
        self._update_controls()

    def _open_folder(self):
        folder = QtW.QFileDialog.getExistingDirectory(self, '选择回放原图文件夹', self._folder)
        if not folder:
            return
        try:
            paths = discover_images([Path(folder)], recursive=False)
        except OSError as error:
            QtW.QMessageBox.warning(self, '无法读取文件夹', error_text(str(error), '无法读取所选路径。'))
            return
        self._folder = folder
        self.set_source(paths, folder)
        if not paths:
            self.summary.setText('文件夹里没有可回放的图片')

    def _fill_table(self):
        self.table.clearContents()
        self.table.setRowCount(len(self._frames))
        for row in range(len(self._frames)):
            self._update_row(row)
        if self._frames:
            self.table.setCurrentCell(0, 1)
        self._show_selected()

    def _update_row(self, row):
        frame = self._frames[row]
        result = frame.result
        values = (str(row + 1), frame.path.name, '—' if frame.sent_ms is None else f'{frame.sent_ms} ms',
                  frame.state, '—' if result is None or result.count is None else str(result.count),
                  '—' if result is None else f'{round(result.elapsed * 1000)} ms')
        for column, value in enumerate(values):
            item = self.table.item(row, column)
            if item is None:
                item = QtW.QTableWidgetItem()
                self.table.setItem(row, column, item)
                if column != 1:
                    item.setTextAlignment(QtCore.Qt.AlignCenter)
            item.setText(value)
        self.table.item(row, 1).setToolTip(str(frame.path))
        detail = ''
        if result:
            detail = error_text(result.error, '这帧检测失败。') if result.error else STATUS_HELP.get(result.status, '')
        self.table.item(row, 3).setToolTip(detail)

    def _start(self):
        if self._running or not self._frames:
            return
        try:
            self._detector = PaperDetector(recipe=self.settings.recipe())
        except Exception as error:
            QtW.QMessageBox.warning(self, '无法开始回放', error_text(str(error), '无法加载检测设置。'))
            return
        self._frames = [ReplayFrame(entry.path) for entry in self._frames]
        self._last_preview = None
        self._fill_table()
        self._first = self.first.value() - 1
        self._next = self._first
        self._end = self.last.value()
        self._production = bool(self.mode.currentData())
        self._running = True
        self._stopped = False
        self._analyzed = self._skipped = self._failed = 0
        self.latest.setText('最新单帧  —')
        self._update_controls()
        self._started = perf_counter()
        self._timer.start(round(1000 / self.fps.value()))
        self._send_frame()

    def _send_frame(self):
        if not self._running or self._stopped or self._next >= self._end:
            return
        row = self._next
        self._next += 1
        frame = self._frames[row]
        frame.sent_ms = round((perf_counter() - self._started) * 1000)
        if self._job is None:
            self._launch(row)
        elif self._production:
            frame.state = '忙时跳过'
            self._skipped += 1
        else:
            frame.state = '排队中'
            self._pending.append(row)
        self._update_row(row)
        if self._next == self._end:
            self._timer.stop()
        self._refresh()

    def _launch(self, row):
        frame = self._frames[row]
        frame.state = '检测中'
        self._update_row(row)
        self._job_row = row
        self._job = FrameJob(frame.path, self._detector, self.settings, self)
        self._job.finished.connect(self._frame_done)
        self._job.start()

    def _frame_done(self):
        job, row = self._job, self._job_row
        self._job = None
        frame = self._frames[row]
        result = frame.result = job.result
        job.deleteLater()
        frame.state = STATUS_NAMES.get(result.status, '已检测')
        if result.count is None:
            self._failed += 1
            self.latest.setText('过曝，请降低曝光重拍' if result.status == 'overexposed' else '最新单帧  —')
        else:
            self._analyzed += 1
            self.latest.setText(f'最新单帧  {result.count}')
        self._update_row(row)
        if self.follow.isChecked() and result.count is not None:
            self.table.setCurrentCell(row, 1)
        if self.table.currentRow() == row:
            self._show_selected()
        if self._pending:
            self._launch(self._pending.popleft())
        self._refresh()

    def _refresh(self):
        idle = not (self._timer.isActive() or self._job is not None or self._pending)
        if self._stopped:
            status = '已停止' if idle else '正在停止'
        else:
            status = '回放完成' if idle else '回放中'
        self.summary.setText(f'{status} · 已送 {self._next-self._first}/{self._end-self._first} 帧 · '
                             f'已检测 {self._analyzed} · 跳过 {self._skipped} · 失败 {self._failed}')
        if idle:
            self._running = False
            self._update_controls()
            if self._close_pending:
                super().reject()

    def _stop(self):
        self._stopped = True
        self._timer.stop()
        while self._pending:
            row = self._pending.popleft()
            self._frames[row].state = '已取消'
            self._update_row(row)
        self.stop.setEnabled(False)
        self._refresh()

    def _update_controls(self):
        for widget in (self.choose_folder, self.first, self.last, self.fps, self.mode):
            widget.setEnabled(not self._running)
        self.start.setEnabled(not self._running and bool(self._frames))
        self.stop.setEnabled(self._running)

    def _selected_frame(self):
        row = self.table.currentRow()
        return self._frames[row] if 0 <= row < len(self._frames) else None

    def _show_selected(self):
        selected = self._selected_frame()
        if selected is None:
            self.view.set_placeholder('选中一帧查看原图和检测框')
        elif self._last_preview and self._last_preview[0] == selected.path:
            marks = selected.result.marks if selected.result else ()
            self.view.show_image(self._last_preview[1], (selected.path, id(selected.result)), marks)
        else:
            self.view.set_placeholder('正在读取原图…')
            if selected.path not in self._loading:
                self._loading.add(selected.path)
                task = PreviewJob(selected.path)
                task.signals.ready.connect(self._preview_ready)
                QtCore.QThreadPool.globalInstance().start(task)

    def _preview_ready(self, path, preview, error):
        self._loading.discard(path)
        selected = self._selected_frame()
        if selected is None or path != selected.path:
            return
        if preview is None:
            self.view.set_placeholder(error_text(error, '无法读取原图'))
        else:
            self._last_preview = (path, preview)
            self._show_selected()

    def _focus_selected(self):
        frame = self._selected_frame()
        if frame and frame.result:
            self.view.focus_marks(frame.result.marks)

    def reject(self):
        if self._running:
            self._close_pending = True
            self._stop()
            return
        super().reject()
