"""Run detectors and copy their standard exports outside the Qt UI thread."""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter
from uuid import uuid4

from PyQt5 import QtCore

from ..api import DetectionResult, PaperDetector
from ..recipe import Recipe


ALGORITHMS = {
    'tracks_existing_v1': '通用轨迹法',
    'regions_generic_v1': '通用框检测',
    'nail_films_v2': '美甲专用',
    'corrugated_side_v2': '框瓦楞纸',
    'corrugated_wave_projection_strip_v2': '波浪瓦楞纸',
}
CORRUGATED = ('corrugated_side_v2', 'corrugated_wave_projection_strip_v2')
FLUTE_NAMES = {1: '单瓦', 2: '双瓦'}
DIRECTION_NAMES = {'auto': '自动判断', 'keep': '保持原方向', 'ccw90': '逆时针 90°'}
IMAGE_SUFFIXES = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp'}
STATUS_NAMES = {
    'ok': '完成',
    'review_required': '待复核',
    'insufficient_evidence': '证据不足',
    'overexposed': '过曝重拍',
    'no_period': '周期不明确',
    'no_peaks': '未找到有效峰',
    'no_tracks': '未找到轨迹',
    'no_periodic_signal': '未找到重复的薄膜亮线',
    'no_films': '未找到薄膜叠层',
    'error': '失败',
}
UNIT_NAMES = {'paper_edge': '条纸边', 'optical_unit': '个可见结构', 'board': '张纸板', 'film': '层薄膜'}


@dataclass(frozen=True)
class RunSettings:
    recipe_id: str
    flute_layers: int | None = None
    orientation: str = 'auto'

    @property
    def label(self) -> str:
        material = FLUTE_NAMES.get(self.flute_layers)
        return f'{ALGORITHMS[self.recipe_id]} · {material}' if material else ALGORITHMS[self.recipe_id]

    def recipe(self, full_debug: bool = False) -> Recipe:
        recipe = Recipe.load(self.recipe_id)
        if self.recipe_id in CORRUGATED:
            if self.flute_layers not in FLUTE_NAMES:
                raise ValueError('请选择单瓦或双瓦')
            capture = replace(recipe.capture_profile,
                              metadata={**recipe.capture_profile.metadata, 'flute_layers_per_board': self.flute_layers})
            recipe = replace(recipe, capture_profile=capture)
            if self.recipe_id == 'corrugated_wave_projection_strip_v2':
                grouping = replace(recipe.parameters.grouping, flute_layers_per_board=self.flute_layers)
                recipe = replace(recipe, parameters=replace(recipe.parameters, grouping=grouping))
        if full_debug:
            recipe = replace(recipe, runtime=replace(recipe.runtime, export='full_debug'))
        return recipe


@dataclass(frozen=True)
class Mark:
    number: int
    points: tuple[tuple[float, float], ...]
    closed: bool = False
    review: bool = False


def display_measurement(result: DetectionResult) -> tuple[str, int | None]:
    """Keep invalid camera frames out of the count and reference difference."""
    if result.status == 'insufficient_evidence' and result.raw_result.debug_info.get(
            'region_detection', {}).get('overexposed'):
        return 'overexposed', None
    return result.status, result.count


def original_marks(result: DetectionResult) -> tuple[Mark, ...]:
    marks = [Mark(box['number'], tuple((x, y) for x, y in box.get('input_outline', box['input_polygon'])), closed=True,
                  review=box.get('instance_state') == 'uncertain' or box.get('thickness_inferred', False))
             for box in result.boxes if box.get('input_polygon')]
    marks.extend(Mark(track['number'], tuple((obs['input_x'], obs['input_y']) for obs in track['observations']))
                 for track in result.tracks if track['observations'])
    marks.extend(Mark(film['number'], ((film['input_x'], film['input_y']),), review=film['evidence'] < 0.6)
                 for film in result.films)
    return tuple(marks)


@dataclass(frozen=True)
class ImageResult:
    path: Path
    settings: RunSettings
    elapsed: float
    status: str
    count: int | None = None
    count_unit: str = ''
    confidence: float | None = None
    warnings: tuple[str, ...] = ()
    error: str = ''
    output_error: str = ''
    marks: tuple[Mark, ...] = ()
    output: Path | None = None
    full_debug: bool = False
    applied_rotation: int | None = None
    direction_reliable: bool | None = None

    @property
    def image_file(self) -> Path | None:
        if self.output is None:
            return None
        path = self.output / 'result_overlay.png'
        return path if path.is_file() else None

    @property
    def direction_label(self) -> str:
        if self.applied_rotation is None:
            return ''
        rotation = f'逆时针 {self.applied_rotation}°' if self.applied_rotation else '保留原方向'
        if self.settings.orientation != 'auto':
            return f'手动 · {rotation}'
        mode = '方向待复核' if self.direction_reliable is False else '自动'
        return f'{mode} · {rotation}'


def discover_images(inputs: list[Path], recursive: bool = True) -> list[Path]:
    discovered = {}
    for input_path in inputs:
        if input_path.is_dir():
            files = input_path.rglob('*') if recursive else input_path.iterdir()
            candidates = sorted(path for path in files if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())
        elif input_path.is_file() and input_path.suffix.lower() in IMAGE_SUFFIXES:
            candidates = [input_path]
        else:
            candidates = []
        for path in candidates:
            resolved = path.resolve()
            discovered[resolved] = None
    return list(discovered)


class DetectionJob(QtCore.QThread):
    image_started = QtCore.pyqtSignal(object)
    image_finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, paths, settings, scratch, full_debug, parent=None):
        super().__init__(parent)
        self.paths = tuple(paths)
        self.settings = settings
        self.scratch = scratch
        self.full_debug = full_debug

    def run(self):
        try:
            detector = PaperDetector(recipe=self.settings.recipe(self.full_debug))
        except Exception as error:
            self.failed.emit(str(error))
            return
        for path in self.paths:
            if self.isInterruptionRequested():
                break
            self.image_started.emit(path)
            self.image_finished.emit(self._detect(path, detector))

    def _detect(self, path: Path, detector: PaperDetector) -> ImageResult:
        start = perf_counter()
        try:
            result = detector.detect(path, orientation=self.settings.orientation)
            marks = original_marks(result)
            direction = result.raw_result.debug_info['input_orientation']
        except Exception as error:
            return ImageResult(path, self.settings, perf_counter() - start, 'error', error=str(error))
        elapsed = perf_counter() - start
        output = None
        output_error = ''
        try:
            from ..compact_output import save_compact
            from ..visualization import save_debug

            directory = Path(mkdtemp(prefix='image_', dir=self.scratch))
            exporter = save_debug if self.full_debug else save_compact
            exporter(result.raw_result, directory, detector.config)
            output = directory
        except Exception as error:
            output_error = str(error)
        status, count = display_measurement(result)
        return ImageResult(path, self.settings, elapsed, status, count=count,
                           count_unit=result.count_unit, confidence=result.confidence,
                           warnings=tuple(result.warnings), output_error=output_error, marks=marks,
                           output=output, full_debug=self.full_debug,
                           applied_rotation=direction['applied_ccw_degrees'],
                           direction_reliable=direction['axis_estimation'].get('reliable'))


def save_result_image(source: Path, destination: Path) -> None:
    content = source.read_bytes()
    output = QtCore.QSaveFile(str(destination))
    if not output.open(QtCore.QIODevice.WriteOnly):
        raise OSError(output.errorString())
    if output.write(content) != len(content):
        message = output.errorString()
        output.cancelWriting()
        raise OSError(message)
    if not output.commit():
        raise OSError(output.errorString())


def write_report(records: tuple[tuple[ImageResult, int | None], ...], destination: Path,
                 interrupted, progress) -> Path | None:
    """Publish a complete export using a new folder within the chosen destination."""
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    final = destination / f'纸张检测_{stamp}_{uuid4().hex[:6]}'
    with TemporaryDirectory(prefix='.paper_counter_', dir=destination) as directory:
        stage = Path(directory)
        rows = []
        for index, (record, reference) in enumerate(records, 1):
            if interrupted():
                return None
            name = f'{index:04d}_{record.path.name[:64]}'.rstrip(' .')
            if record.output is not None:
                shutil.copytree(record.output, stage / name)
            difference = record.count - reference if record.count is not None and reference is not None else None
            rows.append({
                'image': str(record.path),
                'algorithm': ALGORITHMS[record.settings.recipe_id],
                **asdict(record.settings),
                'rotate_ccw': record.settings.orientation == 'ccw90',
                'applied_rotation_ccw_degrees': record.applied_rotation,
                'direction_reliable': record.direction_reliable,
                'count': record.count,
                'count_unit': record.count_unit,
                'reference_count': reference,
                'difference': difference,
                'status': record.status,
                'elapsed_seconds': round(record.elapsed, 3),
                'confidence': record.confidence,
                'warnings': list(record.warnings),
                'error': record.error,
                'output_error': record.output_error,
                'full_debug': record.full_debug,
                'output_directory': name if record.output is not None else None,
            })
            progress(index, len(records))
        if interrupted():
            return None
        with (stage / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(dict(row, warnings='\n'.join(row['warnings'])) for row in rows)
        (stage / 'summary.json').write_text(json.dumps({'results': rows}, ensure_ascii=False, indent=2,
                                                      allow_nan=False), encoding='utf-8')
        stage.rename(final)
    return final


class ExportJob(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int)
    exported = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, records, destination, parent=None):
        super().__init__(parent)
        self.records = tuple(records)
        self.destination = destination

    def run(self):
        try:
            path = write_report(self.records, self.destination, self.isInterruptionRequested, self.progress.emit)
            self.exported.emit(path)
        except Exception as error:
            self.failed.emit(str(error))
