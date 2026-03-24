"""
Trains an Isolation Forest on synthetic normal transaction data and
serialises the model + scaler to disk.

Usage:
    python training/train_model.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def generate_normal_transactions(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    return pd.DataFrame({
        "amount":      np.abs(rng.lognormal(mean=3.5, sigma=1.2, size=n)),   # typical: ~$30–$500
        "hour_of_day": rng.integers(7, 22, size=n),                           # daytime bias
        "day_of_week": rng.integers(0, 7, size=n),
        "is_online":   rng.choice([0, 1], size=n, p=[0.65, 0.35]).astype(float),
        "amount_log":  np.log1p(np.abs(rng.lognormal(mean=3.5, sigma=1.2, size=n))),
    })


def main():
    print("Generating synthetic normal transaction data...")
    df = generate_normal_transactions(n=10_000)

    print(f"Training on {len(df):,} samples | Features: {list(df.columns)}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,  # expect ~5% anomalies
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    # Evaluate on held-out synthetic anomalies
    anomaly_data = pd.DataFrame({
        "amount":      [5000, 8000, 12000, 0.01, 9999],
        "hour_of_day": [3, 2, 4, 1, 3],
        "day_of_week": [6, 0, 5, 6, 0],
        "is_online":   [1.0, 1.0, 1.0, 0.0, 1.0],
        "amount_log":  [np.log1p(x) for x in [5000, 8000, 12000, 0.01, 9999]],
    })
    X_anomaly_scaled = scaler.transform(anomaly_data)
    anomaly_scores = model.decision_function(X_anomaly_scaled)
    print(f"Anomaly decision scores (negative = anomalous): {anomaly_scores.round(3)}")
    assert all(s < 0 for s in anomaly_scores), "All synthetic anomalies should score negative"

    model_path = MODELS_DIR / "isolation_forest_v1.pkl"
    scaler_path = MODELS_DIR / "scaler_v1.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Model saved  → {model_path}")
    print(f"Scaler saved → {scaler_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
