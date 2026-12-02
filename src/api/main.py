"""Kerangka FastAPI service untuk prediksi durasi pengiriman (selaras dengan T2/T3)."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.data.config import SCHEDULED_BY_MODE

app = FastAPI(
    title="DataCo Shipping Duration Estimator",
    version="0.1.0",
)

BASELINE_MEDIAN_BY_MODE = {
    "Standard Class": 4.0,
    "Second Class": 4.0,
    "First Class": 2.0,
    "Same Day": 0.0,
}


class PredictRequest(BaseModel):
    shipping_mode: Literal["Same Day", "First Class", "Second Class", "Standard Class"]
    order_hour: int = Field(..., ge=0, le=23)
    order_region: str = Field(..., min_length=1)
    category_name: str = Field(..., min_length=1)
    total_order_quantity: int = Field(..., ge=1)


class PredictResponse(BaseModel):
    predicted_days: float
    scheduled_days: int
    model_source: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if req.shipping_mode == "Same Day":
        eta = 0.0 if req.order_hour < 12 else 1.0
    else:
        eta = BASELINE_MEDIAN_BY_MODE[req.shipping_mode]
    return PredictResponse(
        predicted_days=eta,
        scheduled_days=SCHEDULED_BY_MODE[req.shipping_mode],
        model_source="baseline_fallback",
    )
