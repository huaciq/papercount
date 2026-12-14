"""Paper Counter's desktop test workspace."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

from PyQt5 import QtCore, QtGui, QtWidgets as QtW

from .messages import STATUS_HELP, diagnostic_text, error_text
from .preview import ImageView, Preview, PreviewJob
from .tasks import (ALGORITHMS, CORRUGATED, DIRECTION_NAMES, FLUTE_NAMES, IMAGE_SUFFIXES, STATUS_NAMES,
                    UNIT_NAMES, DetectionJob, ExportJob, RunSettings, discover_images, save_result_image)


def button(text, action=None, role=None):
    widget = QtW.QPushButton(text)
    if action is not None:
        widget.clicked.connect(action)
    if role is not None:
        widget.setProperty('role', role)
    return widget


def label(text='', name=None):
    widget = QtW.QLabel(text)
    if name is not None:
        widget.setObjectName(name)
    return widget


def horizontal(*widgets):
    layout = QtW.QHBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    return layout


class MainWindow(QtW.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('纸张计数')
        self.setAcceptDrops(True)
        self.setMinimumSize(970, 640)
        self.resize(1380, 845)
        self._settings = QtCore.QSettings()
        self._scratch_space = TemporaryDirectory(prefix='paper_counter_gui_')
        self.scratch = Path(self._scratch_space.name)
        self.paths = []
        self._rows = {}
        self.results = {}
        self.references = {}
        self._previews = OrderedDict()
        self._pending_previews = set()
        self._unreadable_previews = {}
        self._preview_pool = QtCore.QThreadPool(self)
        self._preview_pool.setMaxThreadCount(2)
        self._job = None
        self._current_job_path = None
        self._close_when_idle = False
        self._last_export = None
        self._build()
        geometry = self._settings.value('geometry')
        if isinstance(geometry, QtCore.QByteArray):
            self.restoreGeometry(geometry)
        self._apply_settings()
        self.statusBar().showMessage('打开或拖入图片和文件夹即可开始')

    def _build(self):
        central = QtW.QWidget()
        outer = QtW.QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(central)
        outer.addWidget(self._top_bar())
        workspace = QtW.QSplitter(QtCore.Qt.Horizontal)
        workspace.setChildrenCollapsible(False)
        workspace.setHandleWidth(6)
        workspace.addWidget(self._sidebar())
        workspace.addWidget(self._workspace())
        workspace.setSizes([342, 1038])
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        outer.addWidget(workspace, 1)

    def _top_bar(self):
        bar = QtW.QFrame()
        bar.setObjectName('topBar')
        row = QtW.QHBoxLayout(bar)
        row.setContentsMargins(20, 12, 16, 12)
        row.addWidget(label('纸张计数', 'appTitle'))
        row.addStretch(1)
        self.add_images = button('添加图片', self._open_images)
        self.add_images.setShortcut(QtGui.QKeySequence.Open)
        self.add_images.setToolTip('添加一张或多张图片（Ctrl+O）')
        self.add_folder = button('添加文件夹', self._open_folder)
        self.add_folder.setShortcut('Ctrl+Shift+O')
        self.camera_replay = button('相机回放', self._open_replay)
        self.export_button = button('导出结果')
        menu = QtW.QMenu(self.export_button)
        menu.setToolTipsVisible(True)
        self.export_current = menu.addAction('导出当前图片')
        self.export_current.setToolTip('保存当前图片的一张检测结果图')
        self.export_current.triggered.connect(self._export_image)
        self.export_all = menu.addAction('导出当前设置下的全部结果')
        self.export_all.triggered.connect(self._export_batch)
        self.open_output = menu.addAction('打开最近的导出文件夹')
        self.open_output.triggered.connect(self._open_exported)
        self.export_button.setMenu(menu)
        row.addWidget(self.add_images)
        row.addWidget(self.add_folder)
        row.addWidget(self.camera_replay)
        row.addWidget(self.export_button)
        return bar

    def _sidebar(self):
        panel = QtW.QFrame()
        panel.setObjectName('sidebar')
        panel.setMinimumWidth(304)
        panel.setMaximumWidth(475)
        layout = QtW.QVBoxLayout(panel)
        layout.setContentsMargins(14, 16, 14, 12)
        layout.setSpacing(9)
        layout.addWidget(label('检测设置', 'sectionTitle'))

        form = QtW.QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self.algorithm = QtW.QComboBox()
        for recipe_id, name in ALGORITHMS.items():
            self.algorithm.addItem(name, recipe_id)
        saved_recipe = self._settings.value('recipe', next(iter(ALGORITHMS)))
        if saved_recipe == 'nail_film_regions_v1':
            saved_recipe = 'nail_films_v2'
        chosen = self.algorithm.findData(saved_recipe)
        self.algorithm.setCurrentIndex(max(0, chosen))
        form.addRow('算法', self.algorithm)
        self.flute = QtW.QComboBox()
        for layers, name in FLUTE_NAMES.items():
            self.flute.addItem(name, layers)
        self.flute.setCurrentIndex(max(0, self.flute.findData(self._settings.value('flute_layers', 1, type=int))))
        self.flute_label = label('瓦型')
        form.addRow(self.flute_label, self.flute)
        self.direction = QtW.QComboBox()
        for mode, name in DIRECTION_NAMES.items():
            self.direction.addItem(name, mode)
        previous = 'ccw90' if self._settings.value('rotate_ccw', False, type=bool) else 'auto'
        self.direction.setCurrentIndex(max(0, self.direction.findData(self._settings.value('orientation', previous))))
        self.direction.setToolTip('自动判断依据纸边纹理。保持原方向和逆时针 90° 可覆盖自动判断。')
        form.addRow('方向', self.direction)
        layout.addLayout(form)
        self.material_hint = label('', 'muted')
        self.material_hint.setWordWrap(True)
        layout.addWidget(self.material_hint)
        self.full_debug = QtW.QCheckBox('生成过程图和数据')
        self.full_debug.setToolTip('检测时额外生成取样图、曲线和中间数据，供排查用。批量导出时会一起保存。')
        self.recursive = QtW.QCheckBox('包含子文件夹')
        self.recursive.setToolTip('添加文件夹时，同时导入它下面各层子文件夹里的图片。')
        self.recursive.setChecked(True)
        layout.addLayout(horizontal(self.full_debug, self.recursive))

        self.run_current = button('检测当前', lambda: self._run(False), 'primary')
        self.run_current.setShortcut('Ctrl+Return')
        self.run_all = button('检测全部', lambda: self._run(True))
        self.stop = button('停止', self._stop)
        self.stop.setToolTip('当前图片处理完成后停止，保留已经完成的结果。')
        layout.addLayout(horizontal(self.run_current, self.run_all, self.stop))
        line = QtW.QFrame()
        line.setObjectName('divider')
        line.setFixedHeight(1)
        layout.addSpacing(3)
        layout.addWidget(line)
        header = QtW.QHBoxLayout()
        header.addWidget(label('图片队列', 'sectionTitle'))
        self.queue_size = label('0 张', 'muted')
        header.addWidget(self.queue_size)
        header.addStretch()
        self.remove = button('移除', self._remove_current, 'text')
        self.clear_queue = button('清空', lambda: self._remove_paths(set(self.paths)), 'text')
        header.addWidget(self.remove)
        header.addWidget(self.clear_queue)
        layout.addLayout(header)

        self.table = QtW.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['图片', '计数', '状态'])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(33)
        self.table.setSelectionMode(QtW.QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QtW.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtW.QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QtW.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QtW.QHeaderView.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(2, QtW.QHeaderView.Fixed)
        self.table.setColumnWidth(1, 51)
        self.table.setColumnWidth(2, 74)
        self.table.currentCellChanged.connect(self._selection_changed)
        layout.addWidget(self.table, 1)
        self.progress_text = label('等待检测', 'muted')
        self.progress_bar = QtW.QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        layout.addWidget(self.progress_text)
        layout.addWidget(self.progress_bar)
        self.algorithm.currentIndexChanged.connect(self._apply_settings)
        self.flute.currentIndexChanged.connect(self._apply_settings)
        self.direction.currentIndexChanged.connect(self._apply_settings)
        return panel

    def _metric(self, title):
        card = QtW.QFrame()
        card.setObjectName('metric')
        layout = QtW.QVBoxLayout(card)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(3)
        layout.addWidget(label(title, 'muted'))
        return card, layout

    def _workspace(self):
        panel = QtW.QWidget()
        panel.setObjectName('workspace')
        layout = QtW.QVBoxLayout(panel)
        layout.setContentsMargins(16, 14, 16, 10)
        layout.setSpacing(10)
        self.file_name = label('未选择图片', 'fileTitle')
        self.file_name.setSizePolicy(QtW.QSizePolicy.Ignored, QtW.QSizePolicy.Preferred)
        layout.addWidget(self.file_name)
        metrics = QtW.QHBoxLayout()
        metrics.setSpacing(8)
        card, inner = self._metric('检测数量')
        self.count_value = label('—', 'countValue')
        inner.addWidget(self.count_value)
        metrics.addWidget(card, 3)
        card, inner = self._metric('状态')
        self.state = label('等待检测', 'metricValue')
        inner.addWidget(self.state)
        self.detected_direction = label('', 'muted')
        self.detected_direction.setWordWrap(True)
        inner.addWidget(self.detected_direction)
        metrics.addWidget(card, 2)
        card, inner = self._metric('检测耗时')
        self.elapsed = label('—', 'metricValue')
        inner.addWidget(self.elapsed)
        metrics.addWidget(card, 2)
        card, inner = self._metric('参考张数')
        self.reference = QtW.QSpinBox()
        self.reference.setRange(-1, 10_000_000)
        self.reference.setSpecialValueText('未填写')
        self.reference.setToolTip('可输入人工张数以计算偏差')
        self.reference.setFixedWidth(88)
        self.reference.valueChanged.connect(self._reference_changed)
        self.delta = label('差值 —', 'muted')
        inner.addLayout(horizontal(self.reference, self.delta))
        metrics.addWidget(card, 3)
        layout.addLayout(metrics)

        self.original = ImageView('添加或拖入图片后查看原图')
        self.result_view = ImageView('运行检测后查看结果')
        previews = QtW.QSplitter(QtCore.Qt.Horizontal)
        previews.setChildrenCollapsible(False)
        previews.setHandleWidth(8)
        self.original_size = label('', 'muted')
        previews.addWidget(self._preview_panel('原图', self.original, self.original_size))
        self.preview_mode = QtW.QComboBox()
        self.preview_mode.addItems(['原图定位', '算法结果图'])
        self.preview_mode.setToolTip('切换原图坐标标注和算法导出的检测图。')
        self.preview_mode.currentIndexChanged.connect(self._render_result_view)
        previews.addWidget(self._preview_panel('检测结果', self.result_view, self.preview_mode))
        previews.setSizes([500, 500])
        layout.addWidget(previews, 1)

        controls = QtW.QHBoxLayout()
        self.fit = button('适应窗口', self._fit)
        self.fit.setToolTip('也可在任一预览中双击适应窗口。滚轮缩放，按住左键拖动。')
        controls.addWidget(button('−', lambda: self._zoom(1 / 1.2)))
        controls.addWidget(self.fit)
        controls.addWidget(button('+', lambda: self._zoom(1.2)))
        self.focus_detection = button('定位检测区', self._focus_detection)
        controls.addWidget(self.focus_detection)
        self.numbers = QtW.QCheckBox('标注编号')
        self.numbers.toggled.connect(self.result_view.set_numbers)
        controls.addWidget(self.numbers)
        controls.addStretch(1)
        self.diagnostics_toggle = button('诊断详情')
        self.diagnostics_toggle.setCheckable(True)
        controls.addWidget(self.diagnostics_toggle)
        layout.addLayout(controls)
        self.diagnostics = QtW.QPlainTextEdit()
        self.diagnostics.setObjectName('diagnostics')
        self.diagnostics.setReadOnly(True)
        self.diagnostics.setFixedHeight(116)
        self.diagnostics.hide()
        self.diagnostics_toggle.toggled.connect(self.diagnostics.setVisible)
        layout.addWidget(self.diagnostics)
        return panel

    @staticmethod
    def _preview_panel(title, view, control):
        panel = QtW.QFrame()
        panel.setObjectName('previewPanel')
        layout = QtW.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        toolbar = QtW.QWidget()
        toolbar.setFixedHeight(44)
        header = QtW.QHBoxLayout(toolbar)
        header.setContentsMargins(11, 4, 9, 4)
        header.addWidget(label(title, 'sectionTitle'))
        header.addStretch(1)
        header.addWidget(control)
        layout.addWidget(toolbar)
        layout.addWidget(view, 1)
        return panel

    def _run_settings(self):
        recipe = self.algorithm.currentData()
        layers = self.flute.currentData() if recipe in CORRUGATED else None
        return RunSettings(recipe, layers, self.direction.currentData())

    def _apply_settings(self):
        settings = self._run_settings()
        is_corrugated = settings.recipe_id in CORRUGATED
        self.flute.setVisible(is_corrugated)
        self.flute_label.setVisible(is_corrugated)
        self.material_hint.setVisible(is_corrugated)
        self.material_hint.setText('按瓦型将波浪芯层归为整张纸板。' if settings.recipe_id == CORRUGATED[1]
                                   else '按实测接缝分段，瓦型随检测结果记录。')
        for path in self.paths:
            self._update_row(path)
        self._selection_changed()

    def _start_folder(self):
        return self._settings.value('input_dir', str(Path.home()), type=str)

    def _open_images(self):
        extensions = ' '.join(f'*{suffix}' for suffix in sorted(IMAGE_SUFFIXES))
        paths, _ = QtW.QFileDialog.getOpenFileNames(self, '添加图片', self._start_folder(), f'图片 ({extensions})')
        if paths:
            self.add_paths([Path(path) for path in paths])

    def _open_folder(self):
        folder = QtW.QFileDialog.getExistingDirectory(self, '添加文件夹', self._start_folder())
        if folder:
            self.add_paths([Path(folder)])

    def _open_replay(self):
        from .replay import ReplayDialog

        dialog = ReplayDialog(self._run_settings(), self.paths, self._start_folder(), self)
        dialog.exec_()
        dialog.deleteLater()

    def add_paths(self, inputs):
        if self._job is not None:
            return
        try:
            paths = discover_images(inputs, self.recursive.isChecked())
        except OSError as error:
            QtW.QMessageBox.warning(self, '无法读取文件夹', error_text(str(error), '无法读取所选路径。'))
            return
        added = [path for path in paths if path not in self._rows]
        if not added:
            self.statusBar().showMessage('队列没有新增图片' if paths else '没有找到支持的图片', 5000)
            return
        first = len(self.paths)
        self.paths.extend(added)
        self.table.setRowCount(len(self.paths))
        for row, path in enumerate(added, first):
            self._rows[path] = row
            self._update_row(path)
        self._settings.setValue('input_dir', str(inputs[0] if inputs[0].is_dir() else inputs[0].parent))
        if self.table.currentRow() < 0:
            self.table.setCurrentCell(first, 0)
        self._update_controls()
        self.statusBar().showMessage(f'已添加 {len(added)} 张图片', 4500)

    def _current_path(self):
        row = self.table.currentRow()
        return self.paths[row] if 0 <= row < len(self.paths) else None

    def _current_result(self):
        path = self._current_path()
        if path is None or path == self._current_job_path:
            return None
        return self.results.get((path, self._run_settings()))

    def _update_row(self, path):
        record = self.results.get((path, self._run_settings()))
        if path == self._current_job_path:
            state = '检测中'
            record = None
        else:
            state = STATUS_NAMES.get(record.status, '见诊断详情') if record else '待检测'
        row = self._rows[path]
        values = (path.name, str(record.count) if record and record.count is not None else '—', state)
        for column, value in enumerate(values):
            item = self.table.item(row, column)
            if item is None:
                item = QtW.QTableWidgetItem()
                self.table.setItem(row, column, item)
            item.setText(value)
            if column == 0:
                item.setToolTip(str(path))
            else:
                item.setTextAlignment(QtCore.Qt.AlignCenter)
            if column == 2:
                item.setToolTip(STATUS_HELP.get(record.status, '') if record else '')
                colors = {'完成': '#067f63', '失败': '#ba3a35', '检测中': '#006493',
                          '待复核': '#8c5409', '证据不足': '#8c5409'}
                item.setForeground(QtGui.QColor(colors.get(state, '#536578')))

    def _selection_changed(self):
        path = self._current_path()
        self.file_name.setText(path.name if path else '未选择图片')
        self.file_name.setToolTip(str(path) if path else '')
        blocker = QtCore.QSignalBlocker(self.reference)
        self.reference.setValue(self.references.get(path, -1))
        del blocker
        self.reference.setEnabled(path is not None)
        self._render_original()
        self._render_result()
        self._update_controls()

    def _render_original(self):
        path = self._current_path()
        preview = self._previews.get(path)
        if preview is not None:
            self._previews.move_to_end(path)
            self.original.show_image(preview, (path, id(preview)))
            self.original.setToolTip('滚轮缩放，按住左键拖动，双击适应窗口。')
            self.original_size.setText(f'{preview.width} × {preview.height}')
            return
        self.original_size.clear()
        if path is None:
            self.original.set_placeholder('添加或拖入图片后查看原图')
        elif path in self._unreadable_previews:
            self.original.set_placeholder('无法读取原图')
            self.original.setToolTip(error_text(self._unreadable_previews[path], '无法显示这张图片的预览。'))
        else:
            self.original.set_placeholder('正在读取原图…')
            self.original.setToolTip('')
            if path not in self._pending_previews:
                self._pending_previews.add(path)
                task = PreviewJob(path)
                task.signals.ready.connect(self._preview_ready)
                self._preview_pool.start(task)

    def _preview_ready(self, path, preview, error):
        self._pending_previews.discard(path)
        if path not in self._rows:
            return
        if preview is not None:
            self._previews[path] = preview
            while len(self._previews) > 3:
                self._previews.popitem(last=False)
        else:
            self._unreadable_previews[path] = error
        if path == self._current_path():
            self._render_original()
            self._render_result_view()

    def _render_result(self):
        record = self._current_result()
        if record is None:
            self.count_value.setText('—')
            self.elapsed.setText('—')
            self.state.setText('检测中' if self._current_path() and self._current_path() == self._current_job_path
                               else '等待检测')
            self.state.setToolTip('')
            self.detected_direction.clear()
            self.diagnostics.clear()
        else:
            unit = UNIT_NAMES.get(record.count_unit, '')
            self.count_value.setText(f'{record.count} {unit}'.strip() if record.count is not None else '—')
            self.elapsed.setText(f'{record.elapsed:.2f} 秒')
            self.state.setText(STATUS_NAMES.get(record.status, '见诊断详情'))
            self.state.setToolTip(STATUS_HELP.get(record.status, ''))
            self.detected_direction.setText(record.direction_label)
            self.diagnostics.setPlainText(diagnostic_text(record))
            if record.error or record.output_error or record.status == 'overexposed':
                self.diagnostics_toggle.setChecked(True)
        self._update_delta()
        self._render_result_view()

    def _render_result_view(self):
        record = self._current_result()
        processed = self.preview_mode.currentIndex() == 1
        self.numbers.setEnabled(not processed)
        self.focus_detection.setEnabled(bool(record and record.marks and record.path in self._previews))
        if record is None:
            self.result_view.set_placeholder('正在检测…' if self._current_job_path and
                                             self._current_job_path == self._current_path() else '运行检测后查看结果')
        elif record.status == 'overexposed':
            self.result_view.set_placeholder('纸缝过曝无法分辨，请降低曝光后重拍')
        elif record.count is None:
            self.result_view.set_placeholder('检测失败，原因见诊断详情')
        elif processed:
            image_file = record.image_file
            image = QtGui.QImage(str(image_file)) if image_file is not None else QtGui.QImage()
            if image.isNull():
                self.result_view.set_placeholder('当前结果没有可预览的算法图')
            else:
                self.result_view.show_image(Preview(image, image.width(), image.height()), (record.output, 'overlay'))
        else:
            preview = self._previews.get(record.path)
            if preview is None:
                self.result_view.set_placeholder('等待原图预览' if record.path not in self._unreadable_previews
                                                 else '原图预览不可用，可切换到算法结果图')
            else:
                self.result_view.show_image(preview, (id(preview), id(record)), record.marks)

    def _reference_changed(self, value):
        path = self._current_path()
        if path is not None:
            if value < 0:
                self.references.pop(path, None)
            else:
                self.references[path] = value
        self._update_delta()

    def _update_delta(self):
        record = self._current_result()
        reference = self.references.get(self._current_path())
        if record is not None and record.count is not None and reference is not None:
            difference = record.count - reference
            self.delta.setText(f'差值 {difference:+d}' if difference else '差值 0')
        else:
            self.delta.setText('差值 —')

    def _fit(self):
        self.original.fit_image()
        self.result_view.fit_image()

    def _zoom(self, factor):
        self.original.zoom(factor)
        self.result_view.zoom(factor)

    def _focus_detection(self):
        record = self._current_result()
        if record is None or not record.marks:
            return
        self.original.focus_marks(record.marks)
        if self.preview_mode.currentIndex() == 0:
            self.result_view.focus_marks(record.marks)

    def _update_controls(self):
        idle = self._job is None
        current = self._current_path() is not None
        for widget in (self.add_images, self.add_folder, self.camera_replay, self.algorithm, self.flute,
                       self.direction, self.full_debug, self.recursive):
            widget.setEnabled(idle)
        self.remove.setEnabled(idle and current)
        self.clear_queue.setEnabled(idle and bool(self.paths))
        self.run_current.setEnabled(idle and current)
        self.run_all.setEnabled(idle and bool(self.paths))
        self.stop.setEnabled(not idle and not self._job.isInterruptionRequested())
        record = self._current_result()
        can_export = idle and record is not None and record.image_file is not None
        settings = self._run_settings()
        has_results = idle and any((path, settings) in self.results for path in self.paths)
        self.export_current.setEnabled(can_export)
        self.export_all.setEnabled(has_results)
        self.open_output.setEnabled(self._last_export is not None)
        self.export_button.setEnabled(has_results or self._last_export is not None)
        self.queue_size.setText(f'{len(self.paths)} 张')

    def _discard_output(self, record):
        if record is not None and record.output is not None and record.output.resolve().parent == self.scratch.resolve():
            rmtree(record.output, ignore_errors=True)

    def _remove_current(self):
        path = self._current_path()
        if path is not None:
            self._remove_paths({path})

    def _remove_paths(self, paths):
        if self._job is not None or not paths:
            return
        index = self.table.currentRow()
        self.paths = [path for path in self.paths if path not in paths]
        for key in list(self.results):
            if key[0] in paths:
                self._discard_output(self.results.pop(key))
        for path in paths:
            self.references.pop(path, None)
            self._previews.pop(path, None)
            self._unreadable_previews.pop(path, None)
        blocker = QtCore.QSignalBlocker(self.table)
        self.table.clearContents()
        self.table.setRowCount(len(self.paths))
        self._rows = {path: row for row, path in enumerate(self.paths)}
        for path in self.paths:
            self._update_row(path)
        if self.paths:
            self.table.setCurrentCell(min(max(0, index), len(self.paths) - 1), 0)
        del blocker
        self._selection_changed()

    def _run(self, all_images):
        path = self._current_path()
        paths = self.paths if all_images else [path] if path else []
        if self._job is not None or not paths:
            return
        for source in paths:
            self._previews.pop(source, None)
            self._unreadable_previews.pop(source, None)
        self._done = 0
        self._failures = 0
        self._job_error = ''
        self._total = len(paths)
        self.progress_bar.setRange(0, len(paths))
        self.progress_bar.setValue(0)
        self.progress_text.setText(f'正在检测 0/{len(paths)}')
        self._job = DetectionJob(paths, self._run_settings(), self.scratch, self.full_debug.isChecked(), self)
        self._job.image_started.connect(self._image_started)
        self._job.image_finished.connect(self._image_finished)
        self._job.failed.connect(self._job_failed)
        self._job.finished.connect(self._job_finished)
        self._job.start()
        self._render_original()
        self._update_controls()

    def _image_started(self, path):
        self._current_job_path = path
        self._update_row(path)
        if self._current_path() == path:
            self._render_result()
        self.statusBar().showMessage(f'正在检测 {path.name}')

    def _image_finished(self, result):
        key = (result.path, result.settings)
        self._discard_output(self.results.get(key))
        self.results[key] = result
        self._current_job_path = None
        self._done += 1
        self._failures += result.count is None
        self.progress_bar.setValue(self._done)
        self.progress_text.setText(f'已处理 {self._done}/{self._total}')
        self._update_row(result.path)
        if self._current_path() == result.path:
            self._render_result()
        self._update_controls()

    def _stop(self):
        if self._job is not None:
            self._job.requestInterruption()
            self.progress_text.setText('正在停止…')
            self._update_controls()

    def _job_failed(self, error):
        self._job_error = error
        fallback = '检测启动失败，请检查当前检测设置。' if isinstance(self._job, DetectionJob) else '批量导出失败。'
        self.diagnostics.setPlainText(error_text(error, fallback))
        self.diagnostics_toggle.setChecked(True)

    def _job_finished(self):
        job = self._job
        self._job = None
        self._current_job_path = None
        job.deleteLater()
        if isinstance(job, DetectionJob):
            finished = '已停止' if self._done < self._total else '检测完成'
            summary = '检测启动失败' if self._job_error else f'{finished} {self._done}/{self._total}，失败 {self._failures}'
            self.progress_text.setText(summary)
            self.statusBar().showMessage(summary)
        elif self._job_error:
            self.progress_text.setText('导出失败')
            self.statusBar().showMessage('导出失败，原因见诊断详情')
        self._update_controls()
        if self._close_when_idle:
            QtCore.QTimer.singleShot(0, self.close)

    def _export_image(self):
        record = self._current_result()
        source = record.image_file if record is not None else None
        if self._job is not None or source is None:
            return
        base = Path(self._settings.value('export_dir', self._start_folder(), type=str))
        suggested = base / f'{record.path.stem}_检测结果.png'
        selected, _ = QtW.QFileDialog.getSaveFileName(self, '保存当前检测结果图', str(suggested), '检测结果图 (*.png)')
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.lower() != '.png':
            QtW.QMessageBox.warning(self, '无法保存检测结果图', '请使用以 .png 结尾的文件名。')
            return
        try:
            if destination.resolve() == record.path.resolve():
                QtW.QMessageBox.warning(self, '无法保存检测结果图', '请另选文件名，以保留输入原图。')
                return
            save_result_image(source, destination)
        except OSError as error:
            QtW.QMessageBox.warning(self, '保存检测结果图失败', error_text(str(error), '无法写入所选位置。'))
            return
        self._settings.setValue('export_dir', str(destination.parent))
        self._last_export = destination.parent
        self.statusBar().showMessage(f'已保存检测结果图 {destination}')
        self._update_controls()

    def _export_batch(self):
        settings = self._run_settings()
        records = [(self.results[(path, settings)], self.references.get(path)) for path in self.paths
                   if (path, settings) in self.results]
        if self._job is not None or not records:
            return
        base = self._settings.value('export_dir', self._start_folder(), type=str)
        target = QtW.QFileDialog.getExistingDirectory(self, '选择结果导出目录', base)
        if not target:
            return
        self._settings.setValue('export_dir', target)
        self._job_error = ''
        self._job = ExportJob(records, Path(target), self)
        self._job.progress.connect(self._export_progress)
        self._job.exported.connect(self._export_done)
        self._job.failed.connect(self._job_failed)
        self._job.finished.connect(self._job_finished)
        self._export_progress(0, len(records))
        self._job.start()
        self._update_controls()

    def _export_progress(self, done, total):
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)
        self.progress_text.setText(f'正在导出 {done}/{total}')

    def _export_done(self, path):
        if path is None:
            self.progress_text.setText('导出已停止')
            self.statusBar().showMessage('导出已停止')
        else:
            self._last_export = path
            self.progress_text.setText('结果已导出')
            self.statusBar().showMessage(f'已导出到 {path}')

    def _open_exported(self):
        if self._last_export is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self._last_export)))

    def dragEnterEvent(self, event):
        if self._job is None and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if self._job is None and paths:
            self.add_paths(paths)
            event.acceptProposedAction()

    def closeEvent(self, event):
        if self._job is not None:
            self._close_when_idle = True
            self._stop()
            event.ignore()
            return
        self._settings.setValue('geometry', self.saveGeometry())
        self._settings.setValue('recipe', self.algorithm.currentData())
        self._settings.setValue('flute_layers', self.flute.currentData())
        self._settings.setValue('orientation', self.direction.currentData())
        self._preview_pool.clear()
        self._preview_pool.waitForDone()
        self._scratch_space.cleanup()
        event.accept()
