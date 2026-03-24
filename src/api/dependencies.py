from functools import lru_cache

from src.models.anomaly_detector import AnomalyDetector
from src.models.ensemble import EnsembleScorer


@lru_cache(maxsize=1)
def _get_detector() -> AnomalyDetector:
    detector = AnomalyDetector()
    detector.load()
    return detector


def get_scorer() -> EnsembleScorer:
    return EnsembleScorer(_get_detector())
