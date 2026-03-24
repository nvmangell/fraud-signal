"""Unit tests for scoring logic — no model file required."""

import pytest

from src.models.statistical import (
    amount_anomaly_score,
    cross_border_score,
    online_risk_score,
    velocity_risk_score,
)


class TestAmountAnomalyScore:
    def test_typical_amount_scores_low(self):
        score = amount_anomaly_score(85.0)
        assert score < 0.2

    def test_very_large_amount_scores_high(self):
        score = amount_anomaly_score(5000.0)
        assert score > 0.5

    def test_score_bounded_zero_to_one(self):
        for amount in [0.01, 100, 5000, 50000]:
            score = amount_anomaly_score(amount)
            assert 0.0 <= score <= 1.0


class TestVelocityRiskScore:
    def test_normal_hours_score_zero(self):
        for hour in [9, 12, 15, 18, 21]:
            assert velocity_risk_score(hour) == 0.0

    def test_high_risk_hours_score_elevated(self):
        for hour in [1, 2, 3, 4, 5]:
            assert velocity_risk_score(hour) > 0.0


class TestOnlineRiskScore:
    def test_offline_transaction_scores_zero(self):
        assert online_risk_score(is_online=False, amount=1000) == 0.0

    def test_online_low_amount_scores_zero(self):
        assert online_risk_score(is_online=True, amount=50) == 0.0

    def test_online_high_amount_scores_elevated(self):
        assert online_risk_score(is_online=True, amount=600) > 0.0

    def test_online_very_high_amount_scores_highest(self):
        score_medium = online_risk_score(is_online=True, amount=300)
        score_high = online_risk_score(is_online=True, amount=600)
        assert score_high > score_medium


class TestCrossBorderScore:
    def test_domestic_scores_zero(self):
        assert cross_border_score("US") == 0.0

    def test_foreign_scores_elevated(self):
        assert cross_border_score("RU") > 0.0
        assert cross_border_score("NG") > 0.0
