"""Parameters owned by the evidence-guided corrugated strategy."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from ...config import CounterConfig
from ..parameters import RegionPreparationParameters, RegionObservationParameters, strict_fields


@dataclass(frozen=True)
class CorrugatedBoundaryParameters:
    # The default equals the existing minimum cost of retaining a cut. Strong
    # evidence can outweigh a small duration mismatch, while avoiding mandatory
    # cuts through every dark internal liner or texture trough.
    strong_seam_skip_cost: float = .5
    minimum_coverage: float = .9
    maximum_web_fraction: float = .12
    minimum_relative_depth: float = .15

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be a finite nonnegative number')
            if name != 'strong_seam_skip_cost' and value > 1:
                raise ValueError(f'{name} must be between 0 and 1')

    @classmethod
    def from_dict(cls, data):
        return cls(**strict_fields(cls, data, 'corrugated segmentation'))

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class CorrugatedV2Parameters:
    preparation: RegionPreparationParameters = field(default_factory=RegionPreparationParameters)
    observation: RegionObservationParameters = field(default_factory=RegionObservationParameters)
    segmentation: CorrugatedBoundaryParameters = field(default_factory=CorrugatedBoundaryParameters)

    def __post_init__(self):
        for name, kind in [('preparation', RegionPreparationParameters),
                           ('observation', RegionObservationParameters),
                           ('segmentation', CorrugatedBoundaryParameters)]:
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f'{name} must be {kind.__name__}')

    @classmethod
    def from_dict(cls, data):
        values = strict_fields(cls, data, 'corrugated v2 parameters')
        for name, kind in [('preparation', RegionPreparationParameters),
                           ('observation', RegionObservationParameters),
                           ('segmentation', CorrugatedBoundaryParameters)]:
            if name in values:
                values[name] = kind.from_dict(values[name])
        return cls(**values)

    @classmethod
    def from_legacy(cls, config):
        return cls(RegionPreparationParameters.from_legacy(config),
                   RegionObservationParameters.from_legacy(config))

    def to_config(self, runtime):
        return CounterConfig(algorithm='regions', region_material='corrugated', region_structure='auto',
                             region_signal_mode='three_strip', **self.preparation.legacy_fields(),
                             **self.observation.legacy_fields(), **runtime.legacy_fields())

    def to_dict(self):
        return asdict(self)
