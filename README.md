# fraud-signal

A real-time transaction anomaly detection and risk scoring service. Scores incoming financial transactions for fraud risk using an ensemble of Isolation Forest (ML) and interpretable statistical signals, served via a REST API.

![CI](https://github.com/nvmangell/fraud-signal/actions/workflows/ci.yml/badge.svg)

---

## What It Does

Scores a transaction in milliseconds and returns:
- A composite **risk score** (0.0 – 1.0)
- A **risk tier**: LOW / MEDIUM / HIGH / CRITICAL
- A **recommendation**: APPROVE / REVIEW / DECLINE
- A breakdown of **per-signal scores** for auditability

---

## Quick Start

```bash
git clone https://github.com/nvmangell/fraud-signal
cd fraud-signal
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train model (required before running API)
python training/train_model.py

# Start API
uvicorn src.api.main:app --reload
# → Swagger UI at http://localhost:8000/docs
```

**With Docker:**
```bash
docker build -t fraud-signal .
docker run -p 8000:8000 fraud-signal
```

---

## API

### `POST /score`

Score a transaction for fraud risk.

**Request:**
```json
{
  "transaction_id": "txn_8821a",
  "account_id": "acc_001",
  "amount": 4200.00,
  "merchant_category": "electronics",
  "hour_of_day": 3,
  "day_of_week": 6,
  "is_online": true,
  "country_code": "NG"
}
```

**Response:**
```json
{
  "transaction_id": "txn_8821a",
  "risk_score": 0.847,
  "risk_tier": "HIGH",
  "recommendation": "REVIEW",
  "signals": [
    {"name": "isolation_forest",  "score": 0.912, "triggered": true},
    {"name": "amount_anomaly",    "score": 0.780, "triggered": true},
    {"name": "high_risk_hours",   "score": 0.600, "triggered": true},
    {"name": "online_high_value", "score": 0.500, "triggered": true},
    {"name": "cross_border",      "score": 0.200, "triggered": true}
  ],
  "model_version": "isolation_forest_v1",
  "scored_at_ms": 4
}
```

### `GET /health` — Health check
### `GET /model/info` — Model metadata and tier thresholds

---

## Scoring Model

**Ensemble approach:** combining ML + statistical rules for both accuracy and interpretability.

```
Composite Score = 0.55 × ML Score + 0.45 × Statistical Score

ML Score       → Isolation Forest anomaly score (trained on 10K synthetic normal transactions)
Statistical    → Weighted sum of: amount Z-score, hour-of-day risk, online+high-value flag, cross-border flag
```

**Risk tiers:**

| Tier | Score Range | Recommendation |
|---|---|---|
| LOW | < 0.40 | APPROVE |
| MEDIUM | 0.40 – 0.65 | REVIEW |
| HIGH | 0.65 – 0.85 | REVIEW |
| CRITICAL | ≥ 0.85 | DECLINE |

The statistical layer is intentionally kept interpretable — for fraud systems, every decision needs to be explainable, not just accurate.

---

## Testing

```bash
pytest tests/ -v
```

17 tests covering:
- Statistical signal correctness (amount anomaly, velocity, online, cross-border)
- API endpoint contracts (valid input → 200, invalid input → 422)
- Dependency injection via mock scorer (no model file required for API tests)

---

## Training

```bash
python training/train_model.py
```

Trains on 10,000 synthetic normal transactions (log-normal amounts, daytime hours), saves model and scaler to `models/`. Validates that all synthetic anomalies score negative on the Isolation Forest's decision function before saving.

---

## Tech Stack

| Component | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| ML model | scikit-learn Isolation Forest |
| Data / features | NumPy, Pandas |
| Validation | Pydantic v2 |
| Tests | pytest + FastAPI TestClient |
| CI | GitHub Actions |
| Container | Docker |

---

## Project Structure

```
fraud-signal/
├── src/
│   ├── api/
│   │   ├── main.py              FastAPI app
│   │   ├── dependencies.py      DI: detector + scorer singletons
│   │   └── routes/
│   │       ├── scoring.py       POST /score
│   │       └── health.py        GET /health, /model/info
│   ├── models/
│   │   ├── anomaly_detector.py  Isolation Forest wrapper
│   │   ├── statistical.py       Rule-based signal functions
│   │   └── ensemble.py          Composite scorer
│   └── schemas/
│       └── transaction.py       Pydantic request/response models
├── training/
│   └── train_model.py           Model training script
├── models/                      Serialised model artifacts (.pkl)
├── tests/
│   ├── test_scoring.py          Statistical signal unit tests
│   └── test_api.py              API endpoint tests
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```
