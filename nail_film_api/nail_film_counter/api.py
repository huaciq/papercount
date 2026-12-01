# -*- coding: utf-8 -*-
"""Public API: count the carrier films of a nail-tip stack seen from the side."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import FilmConfig
from .film_counter import process_films
from .models import PaperCountResult
from .preprocessing import read_image

ALGORITHM_VERSION = 'films-v2 (2026-11-25)'


@dataclass
class DetectionResult:
    """Compact result. Film coordinates refer to the image passed in."""

    count: int
    status: str
    warnings: list[str]
    confidence: float
    period: float | None
    orientation: str
    original_shape: tuple[int, ...]
    films: list[dict[str, Any]]
    raw_result: PaperCountResult = field(repr=False)
    algorithm_version: str = ALGORITHM_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary, without internal arrays."""
        return deepcopy({
            'count': self.count, 'status': self.status, 'warnings': self.warnings,
            'confidence': self.confidence,
            'confidence_interpretation': 'uncalibrated consistency score; not a probability',
            'period': self.period, 'orientation': self.orientation,
            'original_shape': list(self.original_shape), 'films': self.films,
            'algorithm_version': self.algorithm_version,
            'coordinate_system': 'input image pixels; x to the right, y downwards',
        })


def _load_config(config) -> FilmConfig:
    if config is None:
        return FilmConfig()
    if isinstance(config, FilmConfig):
        return deepcopy(config)
    if isinstance(config, dict):
        return FilmConfig.from_dict(config)
    if isinstance(config, (str, Path)):
        try:
            import yaml
        except ImportError as error:  # optional dependency
            raise ImportError('Reading a YAML config needs PyYAML: pip install PyYAML') from error
        with Path(config).open(encoding='utf-8') as stream:
            data = yaml.safe_load(stream) or {}
        if not isinstance(data, dict):
            raise ValueError('Configuration file must contain a mapping')
        return FilmConfig.from_dict(data)
    raise TypeError('config must be FilmConfig, dict, a YAML path, or None')


class FilmDetector:
    """Reuse one configured detector for many images; writes nothing unless asked."""

    def __init__(self, *, config: FilmConfig | dict | str | Path | None = None, **overrides):
        base = _load_config(config)
        self.config = FilmConfig.from_dict({**base.to_dict(), **overrides}) if overrides else base

    def detect(self, image: str | Path | np.ndarray, *, output_dir: str | Path | None = None) -> DetectionResult:
        """Count films in a file or a uint8/uint16 gray/BGR/opaque BGRA array.

        The film direction (vertical or horizontal lines) is found automatically.
        ``output_dir`` writes result_overlay.png, film_detections.json and debug_info.json.
        """
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f'Image not found: {path}')
            array = read_image(path)
        elif isinstance(image, np.ndarray):
            array = image
        else:
            raise TypeError('image must be a file path or numpy.ndarray')
        if array.ndim not in (2, 3) or array.size == 0:
            raise ValueError('image must be a nonempty gray/BGR/BGRA array')
        if array.ndim == 3 and array.shape[2] not in (3, 4):
            raise ValueError('color images must have 3 (BGR) or 4 (BGRA) channels')
        raw = process_films(array.copy(), self.config)   # caller's array is never modified
        d = raw.debug_info
        if isinstance(image, (str, Path)):
            d['input_image'] = str(Path(image).resolve())
        films = [dict(number=f['number'], input_x=round(f['input_x'], 2), input_y=round(f['input_y'], 2),
                      evidence=round(f['evidence'], 3)) for f in d['films']]
        result = DetectionResult(
            count=int(raw.count), status=d['status'], warnings=list(d['warnings']),
            confidence=round(float(raw.confidence), 4),
            period=None if raw.period is None else round(float(raw.period), 2),
            orientation=d['orientation'].get('films', 'unknown'), original_shape=tuple(array.shape),
            films=films, raw_result=raw)
        if output_dir is not None:
            from .film_output import save_films
            save_films(raw, output_dir, self.config)
        return result


def detect_films(image: str | Path | np.ndarray, *, config: FilmConfig | dict | str | Path | None = None,
                 output_dir: str | Path | None = None, **overrides) -> DetectionResult:
    """One-call entry point; use FilmDetector for repeated calls."""
    return FilmDetector(config=config, **overrides).detect(image, output_dir=output_dir)
