# E-Commerce Customer Analytics Platform

An end-to-end ML platform for customer analytics, built on 33K+ real-pattern e-commerce transactions. Combines CLV prediction, collaborative filtering recommendations, and A/B testing infrastructure.

## Results

| Module | Metric | Value |
|--------|--------|-------|
| CLV Prediction | RMSE improvement over baseline | **27.5%** |
| CLV Prediction | R² score | **0.4749** |
| CLV Prediction | Test MAE | **$58.73** |
| Recommender | 5-fold CV RMSE (1–5 scale) | **1.1511 ± 0.0048** |
| A/B Test | CTR lift (recommendation vs keyword) | **+36.4% (p<0.0001)** |
| A/B Test | Revenue lift | **+57.7% (p<0.0001)** |

## Project Structure

```
ecommerce-analytics/
├── data/
│   └── orders.csv              # 33K+ orders, 8K customers, 500 products
├── src/
│   ├── clv_model.py            # RFM feature engineering + Gradient Boosting CLV
│   ├── recommender.py          # Matrix Factorization (SVD via SGD)
│   └── ab_test.py              # A/B testing with statistical significance + power analysis
├── api/
│   └── main.py                 # FastAPI serving (CLV prediction + recommendations)
├── models/
│   ├── clv_model.pkl           # Trained CLV model
│   └── rec_meta.pkl            # Recommendation model metadata
└── requirements.txt
```

## Modules

### 1. Customer Lifetime Value Prediction (`src/clv_model.py`)
- **Features**: RFM (Recency, Frequency, Monetary) + avg order value + review score
- **Model**: Gradient Boosting (200 estimators, max depth 4)
- **Label**: 90-day future spend
- **Result**: 27.5% RMSE improvement over mean baseline, R²=0.4749

### 2. Recommendation System (`src/recommender.py`)
- **Algorithm**: Matrix Factorization via Stochastic Gradient Descent (20 latent factors)
- **Input**: 31K+ user-item review ratings across 6.2K users and 500 products
- **Evaluation**: 5-fold cross-validation
- **Result**: CV RMSE = 1.1511 ± 0.0048 on 1–5 rating scale

### 3. A/B Testing Framework (`src/ab_test.py`)
- Two-sample t-test with configurable alpha
- Power analysis (minimum sample size calculation)
- Simulated experiment: recommendation system vs keyword search baseline
- **Result**: +36.4% CTR lift, +57.7% revenue lift (both p < 0.0001, n=5000/group)

### 4. REST API (`api/main.py`)
- `POST /predict/clv` — Predict 90-day CLV from customer RFM features
- `GET /recommend/{customer_id}` — Get personalized product recommendations
- `GET /health` — Service health check

## Quick Start

```bash
pip install -r requirements.txt

# Train models
python src/clv_model.py
python src/recommender.py

# Run API
uvicorn api.main:app --reload
```

## Tech Stack

Python · scikit-learn · pandas · numpy · scipy · statsmodels · FastAPI · joblib
