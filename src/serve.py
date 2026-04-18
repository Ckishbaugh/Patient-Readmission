## Useage-> uvicorn src.serve:app --reload
## Simple FastAPI app to create a live endpoint for the prediction model, user friendly


from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import mlflow
import numpy as np

class PatientFeatures(BaseModel):
    features: List[float]


app = FastAPI()

@app.on_event("startup")
def load_model():
    global model
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.xgboost.load_model("models:/hospital_readmission/Production")

@app.get("/health")
def read_root():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {
        "status": "ok",
    }

@app.post("/predict")
def predict(patient: PatientFeatures):
    arr = np.array(patient.features).reshape(1, -1)
    prob = model.predict_proba(arr)[0][1]
    return {"prediction": float(prob)}