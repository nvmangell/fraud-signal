"""Integration tests for the FastAPI endpoints using a mock scorer."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.models.ensemble import EnsembleScorer
from src.schemas.transaction import RiskScoreResponse, RiskSignal
from src.api.dependencies import get_scorer


def make_mock_scorer(risk_score: float = 0.2, tier: str = "LOW") -> EnsembleScorer:
    mock = MagicMock(spec=EnsembleScorer)
    mock.score.return_value = RiskScoreResponse(
        transaction_id="txn_test_001",
        risk_score=risk_score,
        risk_tier=tier,
        recommendation="APPROVE",
        signals=[RiskSignal(name="isolation_forest", score=0.2, triggered=False)],
        model_version="isolation_forest_v1",
        scored_at_ms=3,
    )
    return mock


@pytest.fixture
def client():
    mock_scorer = make_mock_scorer()
    app.dependency_overrides[get_scorer] = lambda: mock_scorer
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class TestHealthEndpoints:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_model_info_returns_200(self, client):
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "model" in data
        assert "risk_tiers" in data


class TestScoringEndpoint:
    VALID_PAYLOAD = {
        "transaction_id": "txn_001",
        "account_id": "acc_abc",
        "amount": 120.0,
        "merchant_category": "retail",
        "hour_of_day": 14,
        "day_of_week": 2,
        "is_online": False,
        "country_code": "US",
    }

    def test_score_valid_transaction_returns_200(self, client):
        response = client.post("/score", json=self.VALID_PAYLOAD)
        assert response.status_code == 200

    def test_score_response_has_required_fields(self, client):
        response = client.post("/score", json=self.VALID_PAYLOAD)
        data = response.json()
        assert "risk_score" in data
        assert "risk_tier" in data
        assert "recommendation" in data
        assert "signals" in data
        assert "model_version" in data

    def test_score_invalid_amount_returns_422(self, client):
        payload = {**self.VALID_PAYLOAD, "amount": -50.0}
        response = client.post("/score", json=payload)
        assert response.status_code == 422

    def test_score_missing_required_field_returns_422(self, client):
        payload = {k: v for k, v in self.VALID_PAYLOAD.items() if k != "transaction_id"}
        response = client.post("/score", json=payload)
        assert response.status_code == 422
