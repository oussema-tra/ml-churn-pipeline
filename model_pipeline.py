"""Pipeline ML modulaire pour la prédiction du churn (Churn_Modelling.csv)."""

import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"

# ---------------------------------------------------------------------------
# Configuration MLflow
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "churn_prediction"
REGISTERED_MODEL_NAME = "churn_random_forest"


def setup_mlflow(tracking_uri=MLFLOW_TRACKING_URI, experiment_name=EXPERIMENT_NAME):
    """Configure MLflow (base SQLite du projet + expérience dédiée)."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge et prétraite les données, puis les sépare en train/test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1.")

    df = pd.read_csv(csv_path)

    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")
    required = set(DROP_COLUMNS + ["Gender"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    if df.isna().any().any():
        df = df.dropna()

    # Encodage de Gender (Female=0, Male=1, identique à LabelEncoder)
    df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

    x = df.drop(columns=DROP_COLUMNS + [TARGET])
    y = df[TARGET]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42, max_depth=None):
    """Entraîne un RandomForestClassifier et le retourne."""
    if len(x_train) == 0 or len(x_train) != len(y_train):
        raise ValueError("x_train et y_train doivent être non vides et de même taille.")
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle et affiche accuracy, rapport et matrice de confusion.

    Returns:
        float: accuracy sur le jeu de test.
    """
    if len(x_test) == 0 or len(x_test) != len(y_test):
        raise ValueError("x_test et y_test doivent être non vides et de même taille.")
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("\nClassification report :")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    return accuracy


def compute_metrics(model, x_test, y_test):
    """Calcule les métriques de classification à enregistrer dans MLflow."""
    y_pred = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }


def train_and_log_model(
    x_train,
    x_test,
    y_train,
    y_test,
    n_estimators=100,
    max_depth=None,
    random_state=42,
    model_path="classifier.joblib",
    run_name=None,
):
    """Entraîne, évalue et enregistre le modèle dans MLflow.

    Enregistre : hyperparamètres (log_param), métriques (log_metric),
    modèle (mlflow.sklearn.log_model) et artefacts (log_artifact).

    Returns:
        tuple: (model, metrics, run_id)
    """
    setup_mlflow()
    run_name = run_name or f"rf_n{n_estimators}_d{max_depth}"

    with mlflow.start_run(run_name=run_name) as run:
        # 1. Hyperparamètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_size", len(x_train))
        mlflow.log_param("test_size", len(x_test))

        # 2. Entraînement + évaluation
        model = train_model(
            x_train, y_train,
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state,
        )
        evaluate_model(model, x_test, y_test)
        metrics = compute_metrics(model, x_test, y_test)

        # 3. Métriques
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # 4. Modèle (avec signature et exemple d'entrée)
        y_pred = model.predict(x_test)
        signature = infer_signature(x_test, y_pred)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=x_test.head(5),
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # 5. Artefacts supplémentaires
        save_model(model, model_path)
        mlflow.log_artifact(model_path)
        mlflow.log_text(classification_report(y_test, y_pred), "classification_report.txt")
        mlflow.log_text(str(confusion_matrix(y_test, y_pred)), "confusion_matrix.txt")

        print(f"Run MLflow terminé : {run.info.run_id}")
        return model, metrics, run.info.run_id


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    if not hasattr(model, "predict"):
        raise TypeError("L'objet à sauvegarder n'est pas un modèle (pas de predict).")
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}. Lancez d'abord --train.")
    return joblib.load(path)


def predict(model, features):
    """Prédit le churn (0 = reste, 1 = part) pour un ou plusieurs clients.

    Args:
        model: modèle entraîné.
        features (list): liste de lignes de 9 valeurs
            [CreditScore, Gender, Age, Tenure, Balance, NumOfProducts,
             HasCrCard, IsActiveMember, EstimatedSalary].

    Returns:
        list: prédictions.
    """
    if not features or any(len(row) != 9 for row in features):
        raise ValueError("Chaque ligne doit contenir exactement 9 valeurs.")
    return model.predict(features).tolist()
