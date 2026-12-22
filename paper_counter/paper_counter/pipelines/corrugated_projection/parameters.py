"""Parameters belong to this strategy; CounterConfig is an export adapter only."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from ...config import CounterConfig
from ..parameters import strict_fields, positive


def fraction(value, name, *, zero=False):
    positive(value, name) if not zero or value != 0 else None
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be a finite fraction')


@dataclass(frozen=True)
class ProjectionPreparation:
    automatic_geometry: bool = True
    padding_px: int = 12
    denoise_sigma: float = .8
    illumination_sigma: float = 25.
    max_pixels: int = 32_000_000
    refine_stack_crop: bool = False
    strip_width_px: int | None = None
    fast_deskew: bool = False

    def __post_init__(self):
        for name in ('automatic_geometry', 'refine_stack_crop', 'fast_deskew'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be boolean')
        for name in ('padding_px', 'max_pixels'):
            positive(getattr(self, name), name, integer=True)
        for name in ('denoise_sigma', 'illumination_sigma'):
            positive(getattr(self, name), name)
        if self.strip_width_px is not None:
            positive(self.strip_width_px, 'strip_width_px', integer=True)
            if self.strip_width_px < 8:
                raise ValueError('strip_width_px must cover at least 8 native pixels')


@dataclass(frozen=True)
class ProjectionObservation:
    windows: int = 5
    window_fraction: float = .4
    smoothing_sigma: float = 1.4
    high_threshold: float = .28
    low_threshold: float = .12
    minimum_band_height: int = 3
    minimum_window_support: float = .6
    minimum_alternations: int = 2
    minimum_raw_contrast: float = 8.
    minimum_repetition_score: float = .2
    minimum_liner_support: float = .55
    valley_split_ratio: float = .7
    wave_coherence_sigma: float = 0.
    minimum_mean_wave_activity: float = 0.
    verify_strip_structure: bool = False

    def __post_init__(self):
        if type(self.verify_strip_structure) is not bool:
            raise ValueError('verify_strip_structure must be boolean')
        for name in ('windows', 'minimum_band_height', 'minimum_alternations'):
            positive(getattr(self, name), name, integer=True)
        if self.windows != 1 and not 3 <= self.windows <= 11:
            raise ValueError('windows must be 1 or between 3 and 11')
        for name in ('window_fraction', 'high_threshold', 'low_threshold', 'minimum_window_support',
                     'minimum_repetition_score', 'minimum_liner_support', 'valley_split_ratio'):
            fraction(getattr(self, name), name)
        if not .1 <= self.window_fraction <= 1 or self.low_threshold >= self.high_threshold:
            raise ValueError('Invalid window fraction or hysteresis thresholds')
        if self.windows == 1 and self.window_fraction != 1:
            raise ValueError('A single projection window must span the full prepared width')
        positive(self.smoothing_sigma, 'smoothing_sigma')
        positive(self.minimum_raw_contrast, 'minimum_raw_contrast')
        if type(self.wave_coherence_sigma) not in (int, float) or not (
                math.isfinite(self.wave_coherence_sigma) and self.wave_coherence_sigma >= 0):
            raise ValueError('wave_coherence_sigma must be finite and nonnegative')
        fraction(self.minimum_mean_wave_activity, 'minimum_mean_wave_activity', zero=True)


@dataclass(frozen=True)
class ProjectionGrouping:
    flute_layers_per_board: int | None = None
    allowed_layers: tuple[int, ...] = (1, 2, 3)
    minimum_seam_coverage: float = .65
    minimum_seam_contrast: float = 10.
    strong_split_score: float = .8
    ambiguity_margin: float = .4
    resync_at_visible_contacts: bool = False

    def __post_init__(self):
        if type(self.resync_at_visible_contacts) is not bool:
            raise ValueError('resync_at_visible_contacts must be boolean')
        k = self.flute_layers_per_board
        if k is not None and (type(k) is not int or k not in (1, 2, 3)):
            raise ValueError('flute_layers_per_board must be null, 1, 2 or 3')
        if not isinstance(self.allowed_layers, (tuple, list)) or not self.allowed_layers:
            raise ValueError('allowed_layers must be a nonempty sequence')
        if any(type(x) is not int or x not in (1, 2, 3) for x in self.allowed_layers):
            raise ValueError('allowed_layers entries must be 1, 2 or 3')
        if len(set(self.allowed_layers)) != len(self.allowed_layers):
            raise ValueError('allowed_layers must not contain duplicates')
        object.__setattr__(self, 'allowed_layers', tuple(sorted(self.allowed_layers)))
        if k is not None and k not in self.allowed_layers:
            raise ValueError('flute_layers_per_board is excluded by allowed_layers')
        for name in ('minimum_seam_coverage', 'strong_split_score'):
            fraction(getattr(self, name), name)
        positive(self.minimum_seam_contrast, 'minimum_seam_contrast')
        positive(self.ambiguity_margin, 'ambiguity_margin')


@dataclass(frozen=True)
class ProjectionParameters:
    preparation: ProjectionPreparation = field(default_factory=ProjectionPreparation)
    observation: ProjectionObservation = field(default_factory=ProjectionObservation)
    grouping: ProjectionGrouping = field(default_factory=ProjectionGrouping)

    @classmethod
    def from_dict(cls, data):
        values = strict_fields(cls, data, 'projection parameters')
        for name, kind in (('preparation', ProjectionPreparation), ('observation', ProjectionObservation),
                           ('grouping', ProjectionGrouping)):
            if name in values:
                values[name] = kind(**strict_fields(kind, values[name], f'projection {name}'))
        return cls(**values)

    def to_dict(self):
        result = asdict(self)
        result['grouping']['allowed_layers'] = list(self.grouping.allowed_layers)
        return result

    def to_config(self, runtime):
        # Keep region compatibility for the exporter. Geometry is owned by projection.
        return CounterConfig(algorithm='regions', **runtime.legacy_fields())
