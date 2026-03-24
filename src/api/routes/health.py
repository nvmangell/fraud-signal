from datetime import datetime

from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Health check")
async def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@router.get("/model/info", summary="Model metadata")
async def model_info():
    return {
        "model": "isolation_forest_v1",
        "ensemble_weights": {"ml": 0.55, "statistical": 0.45},
        "signals": ["isolation_forest", "amount_anomaly", "high_risk_hours", "online_high_value", "cross_border"],
        "risk_tiers": {
            "LOW": "score < 0.40 → APPROVE",
            "MEDIUM": "0.40 ≤ score < 0.65 → REVIEW",
            "HIGH": "0.65 ≤ score < 0.85 → REVIEW",
            "CRITICAL": "score ≥ 0.85 → DECLINE",
        },
    }
