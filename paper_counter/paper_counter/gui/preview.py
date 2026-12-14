"""Native-coordinate image previews with zoom, pan and optional annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..preprocessing import read_image
from .tasks import Mark


@dataclass(frozen=True)
class Preview:
    image: QtGui.QImage
    width: int
    height: int


def load_preview(path: Path) -> Preview:
    pixels = read_image(path)
    height, width = pixels.shape[:2]
    if pixels.dtype == np.uint16:
        pixels = cv2.convertScaleAbs(pixels, alpha=1 / 257)
    elif pixels.dtype != np.uint8:
        raise ValueError('预览支持 8 位和 16 位图片')
    scale = 2600 / max(width, height)
    if scale < 1:
        pixels = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA)
    if pixels.ndim == 2:
        image_format = QtGui.QImage.Format_Grayscale8
    elif pixels.shape[2] == 3:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        image_format = QtGui.QImage.Format_RGB888
    else:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGBA)
        image_format = QtGui.QImage.Format_RGBA8888
    h, w = pixels.shape[:2]
    image = QtGui.QImage(pixels.data, w, h, pixels.strides[0], image_format).copy()
    return Preview(image, width, height)


class PreviewSignals(QtCore.QObject):
    ready = QtCore.pyqtSignal(object, object, str)


class PreviewJob(QtCore.QRunnable):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.signals = PreviewSignals()

    def run(self):
        try:
            preview = load_preview(self.path)
        except Exception as error:
            self.signals.ready.emit(self.path, None, str(error))
        else:
            self.signals.ready.emit(self.path, preview, '')


class ImageView(QtWidgets.QGraphicsView):
    def __init__(self, placeholder: str, parent=None):
        super().__init__(parent)
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setObjectName('imageView')
        self.setMinimumSize(170, 170)
        self.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(self.AnchorUnderMouse)
        self.setResizeAnchor(self.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QtGui.QColor('#17232d'))
        self._placeholder = placeholder
        self._key = None
        self._picture = None
        self._fitted = True
        self._mark_items = []
        self._marks_visible = True
        self._number_items = []
        self._numbers_visible = False

    def set_placeholder(self, message: str):
        if self._picture is not None:
            self.scene().clear()
            self._picture = None
            self._key = None
            self._mark_items.clear()
            self._number_items.clear()
        self._placeholder = message
        self.setDragMode(self.NoDrag)
        self.viewport().update()

    def show_image(self, preview: Preview, key, marks: tuple[Mark, ...] = ()):
        if self._picture is not None and self._key == key:
            return
        self.scene().clear()
        self._mark_items.clear()
        self._number_items.clear()
        self._key = key
        self._picture = self.scene().addPixmap(QtGui.QPixmap.fromImage(preview.image))
        transform = QtGui.QTransform.fromScale(preview.width / preview.image.width(),
                                              preview.height / preview.image.height())
        self._picture.setTransform(transform)
        self.scene().setSceneRect(0, 0, preview.width, preview.height)
        self.setDragMode(self.ScrollHandDrag)
        for mark in marks:
            self._draw_mark(mark)
        self.fit_image()

    def _draw_mark(self, mark: Mark):
        points = [QtCore.QPointF(x, y) for x, y in mark.points]
        path = QtGui.QPainterPath(points[0])
        if len(points) == 1:
            path.addEllipse(points[0], 3, 3)
        else:
            for point in points[1:]:
                path.lineTo(point)
            if mark.closed:
                path.closeSubpath()
        color = QtGui.QColor('#ffbe65' if mark.review else '#47edbd')
        pen = QtGui.QPen(color, 1.6)
        if mark.review:
            pen.setStyle(QtCore.Qt.DashLine)
        pen.setCosmetic(True)
        fill = QtGui.QColor(color)
        fill.setAlpha(30)
        brush = QtGui.QBrush(fill) if mark.closed else QtGui.QBrush()
        item = self.scene().addPath(path, pen, brush)
        item.setVisible(self._marks_visible)
        self._mark_items.append(item)
        label = self.scene().addSimpleText(str(mark.number))
        label.setBrush(color)
        label.setPen(QtGui.QPen(QtGui.QColor('#121f28'), 0.6))
        label.setPos(points[0])
        label.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
        label.setZValue(2)
        label.setVisible(self._numbers_visible and self._marks_visible)
        self._number_items.append(label)

    def set_marks_visible(self, visible: bool):
        self._marks_visible = visible
        for item in self._mark_items:
            item.setVisible(visible)
        for label in self._number_items:
            label.setVisible(visible and self._numbers_visible)

    def set_numbers(self, visible: bool):
        self._numbers_visible = visible
        for label in self._number_items:
            label.setVisible(visible and self._marks_visible)

    def fit_image(self):
        self._fitted = True
        if self._picture is not None:
            self.fitInView(self.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def focus_area(self, area: QtCore.QRectF):
        if self._picture is not None:
            area = area.intersected(self.sceneRect())
            if not area.isEmpty():
                self._fitted = False
                self.fitInView(area, QtCore.Qt.KeepAspectRatio)

    def focus_marks(self, marks: tuple[Mark, ...]):
        if marks:
            xs, ys = zip(*(point for mark in marks for point in mark.points))
            width, height = max(xs) - min(xs), max(ys) - min(ys)
            margin = max(12., .14 * max(width, height))
            self.focus_area(QtCore.QRectF(min(xs) - margin, min(ys) - margin,
                                          width + 2 * margin, height + 2 * margin))

    def zoom(self, factor: float):
        if self._picture is None:
            return
        scale = self.transform().m11()
        if 0.01 <= scale * factor <= 32:
            self._fitted = False
            self.scale(factor, factor)

    def wheelEvent(self, event):
        if self._picture is not None:
            self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)
            event.accept()
        else:
            super().wheelEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit_image()

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._picture is not None:
            self.fit_image()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._picture is None:
            painter = QtGui.QPainter(self.viewport())
            painter.setPen(QtGui.QColor('#b6c4cf'))
            painter.drawText(self.viewport().rect().adjusted(20, 12, -20, -12),
                             QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self._placeholder)
