"""Nail-tip carrier film counting (美甲薄膜计数)."""
from .api import ALGORITHM_VERSION, DetectionResult, FilmDetector, detect_films
from .config import FilmConfig

__version__ = '0.1.1'
__all__ = ['detect_films', 'FilmDetector', 'FilmConfig', 'DetectionResult', 'ALGORITHM_VERSION', '__version__']
