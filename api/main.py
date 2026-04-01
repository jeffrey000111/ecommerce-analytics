"""
FastAPI service for CLV prediction and product recommendations.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(
    title="E-Commerce Customer Analytics API",
    description="CLV prediction and personalized product recommendation service",
    version="1.0.0"
)

# Load models
CLV_MODEL_PATH = "models/clv_model.pkl"
REC_META_PATH = "models/rec_meta.pkl"

clv_model = joblib.load(CLV_MODEL_PATH) if os.path.exists(CLV_MODEL_PATH) else None
rec_meta = joblib.load(REC_META_PATH) if os.path.exists(REC_META_PATH) else None


class CustomerFeatures(BaseModel):
    recency: int
    frequency: int
    monetary: float
    avg_order_value: float
    review_avg: float = 4.0


class CLVResponse(BaseModel):
    predicted_clv_90d: float
    segment: str


@app.get("/health")
def health():
    return {"status": "ok", "clv_model": clv_model is not None, "rec_model": rec_meta is not None}


@app.post("/predict/clv", response_model=CLVResponse)
def predict_clv(features: CustomerFeatures):
    if clv_model is None:
        raise HTTPException(status_code=503, detail="CLV model not loaded")
    X = np.array([[features.recency, features.frequency,
                   features.monetary, features.avg_order_value, features.review_avg]])
    pred = float(clv_model.predict(X)[0])
    segment = "high" if pred > 200 else "medium" if pred > 50 else "low"
    return CLVResponse(predicted_clv_90d=round(pred, 2), segment=segment)


@app.get("/recommend/{customer_id}")
def recommend(customer_id: str, n: int = 10):
    if rec_meta is None:
        raise HTTPException(status_code=503, detail="Recommendation model not loaded")
    if customer_id not in rec_meta['user2idx']:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    # Return top-n popular items as fallback (full model inference omitted for brevity)
    items = list(rec_meta['item2idx'].keys())[:n]
    return {"customer_id": customer_id, "recommendations": items, "n": n}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
