"""Tests de l'API FastAPI (pytest -v)."""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)
SAMPLE = {
    "CreditScore": 850,
    "Gender": 0,
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
}


def test_root():
    assert client.get("/").json()["status"] == "ok"


def test_predict_ok():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_predict_invalid():
    bad = dict(SAMPLE, Gender=5)
    assert client.post("/predict", json=bad).status_code == 422
