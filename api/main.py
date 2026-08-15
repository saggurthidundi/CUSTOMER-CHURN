from fastapi import FastAPI
from pydantic import BaseModel
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.inference import InferenceEngine

app = FastAPI(title="Telecom Churn API", description="REST API for model inference.")
engine = InferenceEngine()

class Customer(BaseModel):
    tenure: int
    monthly_charges: float
    Contract: str
    InternetService: str
    TechSupport: str

@app.post("/predict")
def get_prediction(customer: Customer):
    prob, pred, factors = engine.predict_churn(customer.dict())
    return {
        "Churn Probability": f"{int(prob * 100)}%",
        "Prediction": pred,
        "Top Factors": factors
    }