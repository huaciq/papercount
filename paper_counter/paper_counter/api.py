"""Installable, file-or-array API for the existing paper detection pipeline."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import CounterConfig
from .models import PaperCountResult
from .preprocessing import read_image, to_gray
from .recipe import Recipe,load_config_or_recipe
from .engine import DetectionEngine
from .contracts import PaperInstance


@dataclass
class DetectionResult:
    """Compact result. All detection coordinates include ROI offsets."""

    count: int
    confidence: float
    status: str
    warnings: list[str]
    period: float | None
    preset: str
    original_shape: tuple[int, ...]
    detection_shape: tuple[int, ...]
    rotation_ccw_degrees: int
    tracks: list[dict[str, Any]]
    raw_result: PaperCountResult = field(repr=False)
    boxes: list[dict[str, Any]] = field(default_factory=list)
    pipeline_id: str = ''
    recipe_id: str = ''
    count_unit: str = ''
    resolved_recipe: dict[str,Any] = field(default_factory=dict)
    instances: list[PaperInstance] = field(default_factory=list)

    @property
    def usable_count(self) -> int | None:
        """Return no reading if the image provides insufficient evidence."""
        return None if self.status == 'insufficient_evidence' else self.count

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary, excluding internal image and signal arrays."""
        data = {
            "count": self.count, "confidence": self.confidence,
            "confidence_interpretation": "uncalibrated consistency score; not a probability",
            "status": self.status, "warnings": self.warnings, "period": self.period,
            "preset": self.preset, "original_shape": list(self.original_shape),
            "detection_shape": list(self.detection_shape),
            "rotation_ccw_degrees": self.rotation_ccw_degrees,
            "coordinate_system": "detection image after requested rotation and optional geometry preprocessing; ROI offsets included; x2/y2 exclusive",
            "geometry_preprocessing": self.raw_result.debug_info.get('geometry_preprocessing'),
            "tracks": self.tracks,
            "boxes": self.boxes,
            "pipeline_id": self.pipeline_id,"recipe_id": self.recipe_id,"count_unit": self.count_unit,
            "resolved_recipe": self.resolved_recipe,
            "instances": [instance.to_dict() for instance in self.instances],
        }
        if self.raw_result.debug_info.get('algorithm')=='corrugated_wave_projection':
            from .pipelines.corrugated_projection.output import public_summary
            data['wave_projection']=public_summary(self.raw_result)
        if self.raw_result.debug_info.get('algorithm') == 'nail_films':
            data['films'] = self.films
        if 'input_orientation' in self.raw_result.debug_info:
            data['input_orientation'] = self.raw_result.debug_info['input_orientation']
        return deepcopy(data)

    @property
    def core_layers(self):
        if self.raw_result.debug_info.get('algorithm')!='corrugated_wave_projection':
            return []
        from .pipelines.corrugated_projection.output import core_coordinates
        return core_coordinates(self.raw_result)

    @property
    def films(self) -> list[dict[str, Any]]:
        """Counted film crossings in the original image."""
        if self.raw_result.debug_info.get('algorithm') != 'nail_films':
            return []
        from .film_output import film_coordinates
        return film_coordinates(self.raw_result)


class PaperDetector:
    """Reuse one configured detector for multiple images, without implicit writes.

    The default selects the latest explicit v4 configuration. ``e3_3`` matches
    the existing CLI default. A custom config replaces the preset completely.
    """

    def __init__(self, *, preset: str | None = None,
                 config: CounterConfig | str | Path | None = None,
                 recipe: Recipe | str | Path | None = None):
        self._explicit_recipe=recipe is not None
        if recipe is not None:
            if config is not None or preset is not None:
                raise ValueError('Choose recipe or preset/config, not both')
            self.recipe=Recipe.load(recipe)
            self.config=self.recipe.to_counter_config()
            self.preset=self.recipe.recipe_id
        elif config is None:
            preset='paper_layers_v4' if preset is None else preset
            filenames = {"tracks": "default.yaml", "regions": "regions.yaml",
                         "paper_layers_v4": "paper_layers_v4.yaml", "e3_3": "default.yaml",
                         "tracks_preprocessed": "tracks_preprocessed.yaml", "corrugated": "corrugated.yaml",
                         "nail_films": "nail_films.yaml"}
            if preset not in filenames:
                raise ValueError(f"Unknown preset: {preset!r}; choose {', '.join(filenames)}")
            self.config = CounterConfig.from_yaml(Path(__file__).parent / "presets" / filenames[preset])
            self.preset = preset
            self.recipe=Recipe.from_legacy(self.config,recipe_id=f'preset_{preset}')
        elif isinstance(config, CounterConfig):
            self.config = deepcopy(config)
            self.preset = "custom"
            self.recipe=Recipe.from_legacy(self.config)
        elif isinstance(config, (str, Path)):
            self.recipe=load_config_or_recipe(config)
            self.config=self.recipe.to_counter_config()
            self._explicit_recipe=self.recipe.compatibility_config is None
            self.preset = "custom"
        else:
            raise TypeError("config must be CounterConfig, a YAML path, or None")

    def detect(self, image: str | Path | np.ndarray, *, rotate_ccw: bool = False, orientation: str | None = None,
               output_dir: str | Path | None = None) -> DetectionResult:
        """Detect a file or uint8/uint16 gray/BGR/opaque BGRA array.

        Set orientation to 'auto' to detect the paper-edge axis. 'keep' and
        'ccw90' fix the axis before detection and keep any small-angle deskew.
        With orientation=None the existing rotate_ccw and recipe behavior applies.
        """
        if not isinstance(rotate_ccw, bool):
            raise TypeError("rotate_ccw must be bool")
        if orientation is not None:
            if not isinstance(orientation, str) or orientation not in ('auto', 'keep', 'ccw90'):
                raise ValueError("orientation must be 'auto', 'keep' or 'ccw90'")
            if rotate_ccw:
                raise ValueError('Choose orientation or rotate_ccw')
        if isinstance(image, (str, Path)):
            array = read_image(image)
        elif isinstance(image, np.ndarray):
            array = image
        else:
            raise TypeError("image must be a file path or numpy.ndarray")
        if array.ndim not in (2, 3) or array.size == 0:
            raise ValueError("image must be a nonempty gray/BGR/BGRA array")
        original_shape = tuple(array.shape)
        if self._explicit_recipe:
            if self.config.to_dict()!=self.recipe.to_counter_config().to_dict():
                raise ValueError('Edit the recipe parameters instead of the compatibility config')
            active_recipe=self.recipe
        else:
            active_recipe=Recipe.from_legacy(self.config,recipe_id=self.recipe.recipe_id)
        rotation = 90 if rotate_ccw or orientation == 'ccw90' else 0
        track_axis = None
        if orientation == 'auto' and active_recipe.pipeline == 'tracks_existing_v1':
            from .paper_geometry import estimate_quarter_turn

            angle, track_axis = estimate_quarter_turn(to_gray(array))
            if track_axis['reliable']:
                rotation = angle
        # Isolate the caller's image from the existing pipeline and result artifacts.
        detection_image = np.rot90(array, 1).copy() if rotation else array.copy()
        raw = DetectionEngine(active_recipe).process(
            detection_image, auto_quarter_turn=orientation not in ('keep', 'ccw90'))
        raw.debug_info.update(
            input_original_shape=list(original_shape),
            rotation_ccw_degrees=rotation,
            coordinate_system="detection image after requested rotation and optional geometry preprocessing; x2/y2 exclusive",
        )
        if orientation is not None:
            geometry = raw.debug_info.get('geometry_preprocessing') or {}
            native_axis = geometry.get('axis_estimation') or {}
            if raw.debug_info.get('algorithm') == 'nail_films':
                native_axis = raw.debug_info['orientation']
            native_rotation = geometry.get('coarse_rotation_ccw_degrees', native_axis.get('chosen_ccw_degrees', 0))
            raw.debug_info['input_orientation'] = {
                'mode': orientation,
                'applied_ccw_degrees': (rotation + native_rotation) % 360,
                'axis_estimation': track_axis if track_axis is not None else native_axis,
            }
            if track_axis is not None and not track_axis['reliable']:
                raw.debug_info.setdefault('warnings', []).append(
                    'Paper-edge direction is uncertain. Select an input direction to verify this result.')
                if raw.debug_info['status'] == 'ok':
                    raw.debug_info['status'] = 'review_required'
        if isinstance(image, (str, Path)):
            raw.debug_info["input_image"] = str(Path(image).resolve())
        from .instances import exported_tracks
        tracks=exported_tracks(raw,original_shape,rotation)
        result = DetectionResult(
            count=int(raw.count), confidence=float(raw.confidence),
            status=raw.debug_info["status"], warnings=list(raw.debug_info.get("warnings", [])),
            period=None if raw.period is None else float(raw.period), preset=self.preset,
            original_shape=original_shape, detection_shape=tuple(raw.debug_info.get('image_shape', detection_image.shape)),
            rotation_ccw_degrees=rotation, tracks=tracks, raw_result=raw,
        )
        if raw.debug_info.get('algorithm') in {'narrow_regions','corrugated_wave_projection'}:
            from .region_output import box_coordinates
            result.boxes=box_coordinates(raw)
        from .instances import counted_instances
        result.pipeline_id=active_recipe.pipeline
        result.recipe_id=active_recipe.recipe_id
        result.count_unit=active_recipe.count_unit
        result.resolved_recipe=active_recipe.to_dict()
        result.instances=counted_instances(result.count,result.count_unit,result.boxes,result.tracks,films=result.films)
        if output_dir is not None:
            from .compact_output import save_compact
            from .visualization import save_debug
            exporter=save_debug if active_recipe.runtime.export=='full_debug' else save_compact
            exporter(raw, output_dir, self.config)
        return result


def detect_papers(image: str | Path | np.ndarray, *, rotate_ccw: bool = False, orientation: str | None = None,
                  preset: str | None = None,
                  config: CounterConfig | str | Path | None = None,
                  recipe: Recipe | str | Path | None = None,
                  output_dir: str | Path | None = None) -> DetectionResult:
    """One-call entry point; use PaperDetector for repeated calls."""
    return PaperDetector(preset=preset, config=config,recipe=recipe).detect(
        image, rotate_ccw=rotate_ccw, orientation=orientation, output_dir=output_dir)
