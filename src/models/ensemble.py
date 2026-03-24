"""
Ensemble scorer: combines Isolation Forest anomaly score with
rule-based statistical signals into a final composite risk score.

Weights are configurable via environment variables.
"""

import logging
import os

from src.models.anomaly_detector import AnomalyDetector, MODEL_VERSION
from src.models.statistical import (
    amount_anomaly_score,
    cross_border_score,
    online_risk_score,
    velocity_risk_score,
)
from src.schemas.transaction import RiskSignal, RiskScoreResponse

logger = logging.getLogger(__name__)

# Ensemble weights (must sum to 1.0)
ML_WEIGHT = float(os.getenv("ML_WEIGHT", "0.55"))
STAT_WEIGHT = 1.0 - ML_WEIGHT


def _tier(score: float) -> tuple[str, str]:
    if score >= 0.85:
        return "CRITICAL", "DECLINE"
    if score >= 0.65:
        return "HIGH", "REVIEW"
    if score >= 0.40:
        return "MEDIUM", "REVIEW"
    return "LOW", "APPROVE"


class EnsembleScorer:
    def __init__(self, detector: AnomalyDetector) -> None:
        self._detector = detector

    def score(self, transaction: dict, latency_ms: int) -> RiskScoreResponse:
        txn_dict = {
            "amount": transaction["amount"],
            "hour_of_day": transaction["hour_of_day"],
            "day_of_week": transaction["day_of_week"],
            "is_online": transaction["is_online"],
        }

        # ML signal
        ml_score = self._detector.score(txn_dict)

        # Statistical signals
        amount_score = amount_anomaly_score(transaction["amount"])
        velocity_score = velocity_risk_score(transaction["hour_of_day"])
        online_score = online_risk_score(transaction["is_online"], transaction["amount"])
        border_score = cross_border_score(transaction["country_code"])

        stat_score = min(
            (amount_score * 0.5) + (velocity_score * 0.25) + (online_score * 0.15) + (border_score * 0.10),
            1.0,
        )

        composite = (ML_WEIGHT * ml_score) + (STAT_WEIGHT * stat_score)
        composite = float(min(max(composite, 0.0), 1.0))

        tier, recommendation = _tier(composite)

        signals = [
            RiskSignal(name="isolation_forest", score=round(ml_score, 4), triggered=ml_score > 0.5),
            RiskSignal(name="amount_anomaly",   score=round(amount_score, 4), triggered=amount_score > 0.4),
            RiskSignal(name="high_risk_hours",  score=round(velocity_score, 4), triggered=velocity_score > 0),
            RiskSignal(name="online_high_value",score=round(online_score, 4), triggered=online_score > 0),
            RiskSignal(name="cross_border",     score=round(border_score, 4), triggered=border_score > 0),
        ]

        logger.info(
            "Scored transaction %s | composite=%.4f | tier=%s",
            transaction["transaction_id"], composite, tier
        )

        return RiskScoreResponse(
            transaction_id=transaction["transaction_id"],
            risk_score=round(composite, 4),
            risk_tier=tier,
            recommendation=recommendation,
            signals=signals,
            model_version=MODEL_VERSION,
            scored_at_ms=latency_ms,
        )
