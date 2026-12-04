"""Atelier 4 : API REST (FastAPI) exposant la fonction predict() du modèle de churn.

Lancer : uvicorn app:app --reload --host 0.0.0.0 --port 8000
Docs   : http://127.0.0.1:8000/docs
"""

import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, prepare_data, predict, save_model, train_model

MODEL_PATH = os.getenv("MODEL_PATH", "classifier.joblib")
DATA_PATH = os.getenv("DATA_PATH", "Churn_Modelling.csv")
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

app = FastAPI(title="Churn Prediction API", version="1.0")
state = {"model": None}


class Customer(BaseModel):
    """Caractéristiques d'un client (Gender : 0 = Female, 1 = Male)."""

    CreditScore: int = Field(..., ge=0, examples=[850])
    Gender: int = Field(..., ge=0, le=1, examples=[0])
    Age: int = Field(..., ge=18, le=120, examples=[43])
    Tenure: int = Field(..., ge=0, examples=[2])
    Balance: float = Field(..., ge=0, examples=[125510.82])
    NumOfProducts: int = Field(..., ge=1, examples=[1])
    HasCrCard: int = Field(..., ge=0, le=1, examples=[1])
    IsActiveMember: int = Field(..., ge=0, le=1, examples=[1])
    EstimatedSalary: float = Field(..., ge=0, examples=[79084.10])


class RetrainParams(BaseModel):
    """Hyperparamètres pour réentraîner le modèle."""

    n_estimators: int = Field(100, ge=1, le=1000)
    random_state: int = 42


def get_model():
    """Charge le modèle depuis le disque (une seule fois) ou lève une erreur 503."""
    if state["model"] is None:
        try:
            state["model"] = load_model(MODEL_PATH)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return state["model"]


@app.get("/")
def root():
    """Vérification de l'état de l'API."""
    return {"status": "ok", "model_path": MODEL_PATH}


@app.post("/predict")
def predict_route(customer: Customer):
    """Prédit si le client quitte la banque (1) ou reste (0)."""
    model = get_model()
    row = [[getattr(customer, name) for name in FEATURES]]
    try:
        # DataFrame avec noms de colonnes, comme à l'entraînement
        result = predict(model, pd.DataFrame(row, columns=FEATURES).values.tolist())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {exc}") from exc
    prediction = int(result[0])
    return {"prediction": prediction, "churn": bool(prediction)}


@app.post("/retrain")
def retrain_route(params: RetrainParams):
    """Réentraîne le modèle avec de nouveaux hyperparamètres (perspective)."""
    try:
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(x_train, y_train, params.n_estimators, params.random_state)
        accuracy = float(model.score(x_test, y_test))
        save_model(model, MODEL_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de réentraînement : {exc}") from exc
    state["model"] = model
    return {"message": "Modèle réentraîné", "accuracy": round(accuracy, 4)}
