"""Tests unitaires de chaque fonction du pipeline (lancer : pytest -v)."""

import pytest

from model_pipeline import (
    evaluate_model, load_model, prepare_data, save_model, train_model,
)

CSV = "Churn_Modelling.csv"


@pytest.fixture(scope="module")
def data():
    return prepare_data(CSV)


def test_prepare_data(data):
    x_train, x_test, y_train, y_test = data
    assert len(x_train) == 8000 and len(x_test) == 2000
    assert x_train.shape[1] == 9
    assert "Exited" not in x_train.columns
    assert set(x_train["Gender"].unique()) <= {0, 1}


def test_prepare_data_errors():
    with pytest.raises(FileNotFoundError):
        prepare_data("inexistant.csv")
    with pytest.raises(ValueError):
        prepare_data(CSV, test_size=1.5)


def test_train_model(data):
    x_train, _, y_train, _ = data
    model = train_model(x_train, y_train, n_estimators=10)
    assert hasattr(model, "predict")
    assert len(model.predict(x_train[:5])) == 5
    with pytest.raises(ValueError):
        train_model(x_train, y_train[:10])


def test_evaluate_model(data):
    x_train, x_test, y_train, y_test = data
    model = train_model(x_train, y_train, n_estimators=10)
    assert 0.7 < evaluate_model(model, x_test, y_test) <= 1.0


def test_save_and_load_model(data, tmp_path):
    x_train, x_test, y_train, _ = data
    model = train_model(x_train, y_train, n_estimators=10)
    path = str(tmp_path / "m.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_test) == model.predict(x_test)).all()
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))
    with pytest.raises(TypeError):
        save_model("pas un modèle", path)
"""Tests unitaires de chaque fonction du pipeline (lancer : pytest -v)."""

import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

CSV = "Churn_Modelling.csv"


@pytest.fixture(scope="module")
def data():
    return prepare_data(CSV)


def test_prepare_data(data):
    x_train, x_test, y_train, y_test = data
    assert len(x_train) == 8000 and len(x_test) == 2000
    assert x_train.shape[1] == 9
    assert "Exited" not in x_train.columns
    assert set(x_train["Gender"].unique()) <= {0, 1}


def test_prepare_data_errors():
    with pytest.raises(FileNotFoundError):
        prepare_data("inexistant.csv")
    with pytest.raises(ValueError):
        prepare_data(CSV, test_size=1.5)


def test_train_model(data):
    x_train, _, y_train, _ = data
    model = train_model(x_train, y_train, n_estimators=10)
    assert hasattr(model, "predict")
    assert len(model.predict(x_train[:5])) == 5
    with pytest.raises(ValueError):
        train_model(x_train, y_train[:10])


def test_evaluate_model(data):
    x_train, x_test, y_train, y_test = data
    model = train_model(x_train, y_train, n_estimators=10)
    assert 0.7 < evaluate_model(model, x_test, y_test) <= 1.0


def test_save_and_load_model(data, tmp_path):
    x_train, x_test, y_train, _ = data
    model = train_model(x_train, y_train, n_estimators=10)
    path = str(tmp_path / "m.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_test) == model.predict(x_test)).all()
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))
    with pytest.raises(TypeError):
        save_model("pas un modèle", path)


def test_predict(data):
    from model_pipeline import predict

    x_train, _, y_train, _ = data
    model = train_model(x_train, y_train, n_estimators=10)
    result = predict(model, [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]])
    assert result[0] in (0, 1)
    with pytest.raises(ValueError):
        predict(model, [[1, 2, 3]])
