"""Settings for the nail carrier-film detector."""
from dataclasses import asdict, dataclass, fields

from ...config import CounterConfig
from ..parameters import strict_fields


@dataclass(frozen=True)
class NailFilmParameters:
    film_orientation: str = CounterConfig.film_orientation
    film_min_pitch: float = CounterConfig.film_min_pitch
    film_max_pitch: float = CounterConfig.film_max_pitch
    film_paths: int = CounterConfig.film_paths
    film_trust: float = CounterConfig.film_trust
    film_irregular_ok: float = CounterConfig.film_irregular_ok

    @classmethod
    def from_dict(cls, data):
        return cls(**strict_fields(cls, data, 'nail film parameters'))

    @classmethod
    def from_legacy(cls, config):
        return cls(**{item.name: getattr(config, item.name) for item in fields(cls)})

    def to_config(self, runtime):
        return CounterConfig(algorithm='films', **self.to_dict(), **runtime.legacy_fields())

    def to_dict(self):
        return asdict(self)
