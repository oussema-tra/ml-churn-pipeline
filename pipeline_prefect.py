"""Ateliers 3 et 5 : pipeline ML orchestré avec Prefect et suivi avec MLflow (Docker).

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (alias : entrainement)
    python pipeline_prefect.py --flow train --n-estimators 200 --max-depth 10
    python pipeline_prefect.py --flow experiments  (plusieurs runs MLflow à comparer)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow all --repo-url <URL_GIT>
"""

import argparse
import subprocess  # nosec B404
import sys

import mlflow
from prefect import flow, task

import main as ml
from model_pipeline import setup_mlflow, train_and_log_model

# Seuls ces fichiers sont analysés (qualité / sécurité) pour rester rapide
FILES = ["model_pipeline.py", "main.py", "app.py", "pipeline_prefect.py"]
DATA = "Churn_Modelling.csv"
MODEL = "classifier.joblib"

# Configurations testées par le flow "experiments"
EXPERIMENTS = [
    {"n_estimators": 50, "max_depth": 5},
    {"n_estimators": 100, "max_depth": 10},
    {"n_estimators": 200, "max_depth": None},
]


def _run(cmd):
    """Exécute une commande shell (liste) et lève une erreur si elle échoue."""
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


def _step_run(name):
    """Ouvre un run MLflow pour une étape du pipeline."""
    setup_mlflow()
    return mlflow.start_run(run_name=name)


# ----------------------------- Tasks : code -----------------------------
@task(name="Cloner le dépôt git")
def clone_repo(repo_url, dest="project"):
    """Récupère le projet depuis le dépôt git distant."""
    _run(["git", "clone", repo_url, dest])


@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les paquets de requirements.txt."""
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])


@task(name="Formatage du code (black)")
def format_code():
    """Formate les fichiers du projet avec black."""
    _run([sys.executable, "-m", "black", "--line-length", "100", *FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    """Vérifie la qualité du code avec flake8."""
    _run([sys.executable, "-m", "flake8", "--max-line-length", "100", *FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    """Analyse de sécurité avec bandit."""
    _run([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    """Exécute les tests unitaires."""
    _run([sys.executable, "-m", "pytest", "-q", "test_pipeline.py", "test_api.py"])


# ----------------------------- Tasks : ML -------------------------------
@task(name="Préparation des données")
def prepare_task():
    """Prépare les données et enregistre un run MLflow Data_Preparation."""
    with _step_run("Data_Preparation"):
        data = ml.run_prepare(DATA)
        mlflow.log_param("data_file", DATA)
        mlflow.log_metric("n_train", len(data[0]))
        mlflow.log_metric("n_test", len(data[1]))
    return data


@task(name="Entraînement + suivi MLflow")
def train_mlflow_task(x_train, x_test, y_train, y_test, n_estimators=100, max_depth=None):
    """Entraîne le modèle, l'enregistre dans MLflow et le sauvegarde (joblib)."""
    model, metrics, run_id = train_and_log_model(
        x_train,
        x_test,
        y_train,
        y_test,
        n_estimators=n_estimators,
        max_depth=max_depth,
        model_path=MODEL,
    )
    print(f"Run MLflow {run_id} : {metrics}")
    return model


@task(name="Sauvegarde du modèle")
def save_task(model):
    """Sauvegarde le modèle et enregistre un run MLflow Model_Saving."""
    with _step_run("Model_Saving"):
        ml.run_save(model, MODEL)
        mlflow.log_param("model_path", MODEL)
        mlflow.log_artifact(MODEL)


@task(name="Chargement du modèle")
def load_task():
    """Charge le modèle et enregistre un run MLflow Model_Loading."""
    with _step_run("Model_Loading"):
        model = ml.run_load(MODEL)
        mlflow.log_param("model_path", MODEL)
    return model


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    """Évalue le modèle et enregistre un run MLflow Model_Evaluation."""
    with _step_run("Model_Evaluation"):
        acc = ml.run_evaluate(model, x_test, y_test)
        if isinstance(acc, (int, float)):
            mlflow.log_metric("accuracy", acc)
    return acc


@task(name="Prédiction")
def predict_task(model):
    return ml.run_predict(model)


@task(name="Lancer l'API FastAPI")
def start_api(host="0.0.0.0", port=8000):  # nosec B104
    """Démarre l'API avec uvicorn (bloquant, Ctrl+C pour arrêter)."""
    _run([sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)])


# ------------------------------- Flows ----------------------------------
@flow(name="code")
def code_flow():
    """Dépendances, formatage, qualité, sécurité, tests."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow(n_estimators=100, max_depth=None):
    """Préparation des données + entraînement suivi par MLflow + sauvegarde."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_mlflow_task(x_train, x_test, y_train, y_test, n_estimators, max_depth)
    save_task(model)


@flow(name="experiments")
def experiments_flow():
    """Lance plusieurs entraînements pour les comparer dans l'interface MLflow."""
    x_train, x_test, y_train, y_test = prepare_task()
    for params in EXPERIMENTS:
        train_mlflow_task(x_train, x_test, y_train, y_test, **params)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle + évaluation + prédiction."""
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)
    predict_task(model)


@flow(name="api")
def api_flow():
    """Lance l'API REST de prédiction."""
    start_api()


@flow(name="all")
def all_flow(repo_url=None, n_estimators=100, max_depth=None):
    """Pipeline complet : (clone) -> code -> prepare -> train (MLflow) -> save -> evaluate."""
    if repo_url:
        clone_repo(repo_url)
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_mlflow_task(x_train, x_test, y_train, y_test, n_estimators, max_depth)
    save_task(model)
    evaluate_task(model, x_test, y_test)
    predict_task(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "experiments", "evaluate", "code", "api"],
        default="all",
    )
    parser.add_argument("--repo-url", default=None, help="URL git à cloner (flow all)")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    args = parser.parse_args()

    if args.flow == "all":
        all_flow(args.repo_url, args.n_estimators, args.max_depth)
    elif args.flow in ("train", "entrainement"):
        train_flow(args.n_estimators, args.max_depth)
    elif args.flow == "experiments":
        experiments_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "api":
        api_flow()
    else:
        code_flow()
