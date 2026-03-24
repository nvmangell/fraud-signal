import time

from fastapi import APIRouter, Depends, HTTPException

from src.models.ensemble import EnsembleScorer
from src.schemas.transaction import TransactionRequest, RiskScoreResponse
from src.api.dependencies import get_scorer

router = APIRouter(prefix="/score", tags=["Scoring"])


@router.post(
    "",
    response_model=RiskScoreResponse,
    summary="Score a transaction for fraud risk",
    description="Returns a composite risk score, tier, recommendation, and per-signal breakdown.",
)
async def score_transaction(
    request: TransactionRequest,
    scorer: EnsembleScorer = Depends(get_scorer),
) -> RiskScoreResponse:
    start = time.perf_counter()

    try:
        result = scorer.score(request.model_dump(), latency_ms=0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {e}")

    latency_ms = int((time.perf_counter() - start) * 1000)
    result.scored_at_ms = latency_ms
    return result
