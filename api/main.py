from pathlib import Path
from typing import Literal
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
artifact = joblib.load(ROOT / "models" / "modelo_churn.pkl")
model = artifact["model"]
FEATURES = artifact["features"]
logger = logging.getLogger("churn-api")
app = FastAPI(title="IBM Telco Churn API", version="1.0.0")

class CustomerInput(BaseModel):
    tenure: int = Field(ge=0, le=100)
    MonthlyCharges: float = Field(ge=0, le=1000)
    TotalCharges: float = Field(ge=0, le=100000)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    TechSupport: Literal["Yes", "No", "No internet service"]

class PredictionResponse(BaseModel):
    prediction: int
    result: str
    churn_probability: float
    model_version: str

@app.get("/")
def home():
    return {"message": "IBM Telco Churn API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.get("/model-info")
def model_info():
    return {"target": artifact["target"], "features": FEATURES,
            "estimator": type(model.named_steps["classifier"]).__name__,
            "training_sklearn_version": artifact["sklearn_version"]}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    try:
        row = pd.DataFrame([customer.model_dump()], columns=FEATURES)
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0, 1])
        return PredictionResponse(prediction=prediction,
            result="Abandonará" if prediction else "No abandonará",
            churn_probability=round(probability, 4), model_version="sesion-1")
    except Exception as exc:
        logger.exception("Fallo de inferencia")
        raise HTTPException(status_code=500, detail="No se pudo generar la predicción") from exc
