"""
Isolation Forest wrapper for transaction anomaly detection.
Trained on synthetic normal transaction patterns.
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "isolation_forest_v1.pkl"
SCALER_PATH = Path(__file__).parent.parent.parent / "models" / "scaler_v1.pkl"
MODEL_VERSION = "isolation_forest_v1"

FEATURES = ["amount", "hour_of_day", "day_of_week", "is_online", "amount_log"]


def _extract_features(transaction: dict) -> np.ndarray:
    return np.array([[
        transaction["amount"],
        transaction["hour_of_day"],
        transaction["day_of_week"],
        float(transaction["is_online"]),
        float(np.log1p(transaction["amount"])),
    ]])


class AnomalyDetector:
    def __init__(self) -> None:
        self._model: IsolationForest | None = None
        self._scaler: StandardScaler | None = None

    def load(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run training/train_model.py first."
            )
        with open(MODEL_PATH, "rb") as f:
            self._model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            self._scaler = pickle.load(f)

    def score(self, transaction: dict) -> float:
        """
        Returns an anomaly score in [0, 1].
        Higher = more anomalous.
        Isolation Forest raw scores are negative for anomalies; we invert and normalise.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        features = _extract_features(transaction)
        scaled = self._scaler.transform(features)

        # decision_function returns negative for anomalies, positive for normals
        raw = self._model.decision_function(scaled)[0]

        # Map to [0, 1]: anomaly score = 1 - sigmoid(raw * 4)
        anomaly_score = 1.0 / (1.0 + float(np.exp(raw * 4)))
        return float(np.clip(anomaly_score, 0.0, 1.0))
