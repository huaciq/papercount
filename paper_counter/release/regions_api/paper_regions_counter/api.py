"""File-or-array entry point for the bundled generic regions pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._engine.api import DetectionResult, PaperDetector


DEFAULT_RECIPE = Path(__file__).parent / '_engine' / 'recipes' / 'materials' / 'regions_generic_v1.yaml'


class RegionsDetector:
    """Configure once and detect each supplied image independently."""

    def __init__(self, *, recipe: str | Path | None = None):
        self._detector = PaperDetector(recipe=DEFAULT_RECIPE if recipe is None else recipe)

    def detect(
        self,
        image: str | Path | np.ndarray,
        *,
        orientation: str = 'auto',
        output_dir: str | Path | None = None,
    ) -> DetectionResult:
        """Count visible structures and optionally export their original-image boxes."""
        if orientation is None:
            raise ValueError("orientation must be 'auto', 'keep' or 'ccw90'")
        return self._detector.detect(image, orientation=orientation, output_dir=output_dir)


def detect_regions(
    image: str | Path | np.ndarray,
    *,
    orientation: str = 'auto',
    output_dir: str | Path | None = None,
    recipe: str | Path | None = None,
) -> DetectionResult:
    """Detect one image with the default recipe or a supplied regions recipe."""
    return RegionsDetector(recipe=recipe).detect(image, orientation=orientation, output_dir=output_dir)
