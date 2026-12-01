# -*- coding: utf-8 -*-
"""Validated settings of the nail-film detector (the only ones the algorithm reads)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class FilmConfig:
    orientation: str = 'auto'       # auto | vertical | horizontal : direction of the film lines in the image
    min_pitch: float = 25.0         # search range of the film spacing, pixels
    max_pitch: float = 150.0
    paths: int = 7                  # curved cuts through the clean dark film band
    trust: float = 0.6              # weight share of agreeing cuts needed to trust their count
    irregular_ok: float = 0.75      # spacing irregularity above this -> review_required
    display_max_width: int = 1600   # width of the exported result image

    def __post_init__(self):
        if self.orientation not in {'auto', 'vertical', 'horizontal'}:
            raise ValueError('orientation must be auto, vertical or horizontal')
        for name in ('min_pitch', 'max_pitch', 'trust', 'irregular_ok'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f'{name} must be a finite number')
        if not 4 <= self.min_pitch < self.max_pitch:
            raise ValueError('pitch range must satisfy 4 <= min_pitch < max_pitch')
        if not 0 <= self.trust <= 1:
            raise ValueError('trust must be in [0, 1]')
        if self.irregular_ok < 0:
            raise ValueError('irregular_ok must be nonnegative')
        for name in ('paths', 'display_max_width'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.display_max_width < 400:
            raise ValueError('display_max_width must be at least 400')

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'FilmConfig':
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # Names read by the shared detection code (film_counter.py / film_output.py).
    film_orientation = property(lambda self: self.orientation)
    film_min_pitch = property(lambda self: self.min_pitch)
    film_max_pitch = property(lambda self: self.max_pitch)
    film_paths = property(lambda self: self.paths)
    film_trust = property(lambda self: self.trust)
    film_irregular_ok = property(lambda self: self.irregular_ok)
