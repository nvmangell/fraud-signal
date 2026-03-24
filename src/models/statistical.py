"""
Rule-based statistical fraud signals.
These are fast, interpretable checks that complement the ML model.
"""

# Amounts above this Z-score threshold relative to typical transactions are flagged
AMOUNT_ZSCORE_THRESHOLD = 3.0

# Hours considered high-risk (late night / early morning)
HIGH_RISK_HOURS = set(range(1, 6))  # 1am - 5am

# Typical transaction amount statistics (would be learned from real data)
TYPICAL_AMOUNT_MEAN = 85.0
TYPICAL_AMOUNT_STD = 120.0


def amount_anomaly_score(amount: float) -> float:
    """Returns [0, 1] score based on how far amount deviates from typical."""
    z = abs(amount - TYPICAL_AMOUNT_MEAN) / TYPICAL_AMOUNT_STD
    # Normalise: z=3 → score≈0.75, z=6 → score≈1.0
    score = min(z / (AMOUNT_ZSCORE_THRESHOLD * 2), 1.0)
    return float(score)


def velocity_risk_score(hour_of_day: int) -> float:
    """Returns elevated score for transactions in high-risk hours."""
    if hour_of_day in HIGH_RISK_HOURS:
        return 0.6
    return 0.0


def online_risk_score(is_online: bool, amount: float) -> float:
    """Online transactions above a threshold carry elevated risk."""
    if is_online and amount > 500:
        return 0.5
    if is_online and amount > 200:
        return 0.25
    return 0.0


def cross_border_score(country_code: str) -> float:
    """Non-domestic transactions get a small bump."""
    return 0.2 if country_code != "US" else 0.0
