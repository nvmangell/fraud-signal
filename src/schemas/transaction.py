from datetime import datetime
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., description="Unique transaction identifier")
    account_id: str = Field(..., description="Account originating the transaction")
    amount: float = Field(..., gt=0, description="Transaction amount")
    merchant_category: str = Field(default="general", description="MCC category code")
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour transaction occurred (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday)")
    is_online: bool = Field(default=False, description="Whether transaction is online/card-not-present")
    country_code: str = Field(default="US", description="ISO country code of merchant")
    occurred_at: datetime = Field(default_factory=datetime.utcnow)


class RiskSignal(BaseModel):
    name: str
    score: float
    triggered: bool


class RiskScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Composite risk score")
    risk_tier: str = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")
    recommendation: str = Field(..., description="APPROVE | REVIEW | DECLINE")
    signals: list[RiskSignal]
    model_version: str
    scored_at_ms: int = Field(..., description="Scoring latency in milliseconds")
