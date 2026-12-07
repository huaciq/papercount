"""Parameters for sampling a film band before regions detection."""
from dataclasses import asdict, dataclass, field

from ...config import CounterConfig
from ..parameters import RegionObservationParameters, positive, strict_fields


@dataclass(frozen=True)
class NailFilmParameters:
    target_spacing_px: float = 18.0
    smoothing_spacing_ratio: float = 0.16
    observation: RegionObservationParameters = field(default_factory=RegionObservationParameters)

    def __post_init__(self):
        positive(self.target_spacing_px, 'target_spacing_px')
        positive(self.smoothing_spacing_ratio, 'smoothing_spacing_ratio')
        if not 8 <= self.target_spacing_px <= min(32, self.observation.max_period_px):
            raise ValueError('Film target spacing must be within the detector period range')
        if self.smoothing_spacing_ratio > 0.25:
            raise ValueError('Film smoothing must preserve contrast between adjacent stripes')

    @classmethod
    def from_dict(cls, data):
        values = strict_fields(cls, data, 'nail film parameters')
        if 'observation' in values:
            values['observation'] = RegionObservationParameters.from_dict(values['observation'])
        return cls(**values)

    def to_config(self, runtime):
        return CounterConfig(
            algorithm='regions',
            region_structure='single_bright',
            region_signal_mode='three_strip',
            geometry_target_spacing=self.target_spacing_px,
            **self.observation.legacy_fields(),
            **runtime.legacy_fields(),
        )

    def to_dict(self):
        return asdict(self)
