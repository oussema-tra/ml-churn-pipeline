"""Atelier 3 : pipeline ML orchestré avec Prefect.

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow all --repo-url <URL_GIT>
"""

import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, task

import main as ml

# Seuls ces fichiers sont analysés (qualité / sécurité) pour rester rapide
FILES = ["model_pipeline.py", "main.py", "app.py", "pipeline_prefect.py"]
DATA = "Churn_Modelling.csv"
MODEL = "classifier.joblib"


def _run(cmd):
    """Exécute une commande shell (liste) et lève une erreur si elle échoue."""
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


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
    return ml.run_prepare(DATA)


@task(name="Entraînement du modèle")
def train_task(x_train, y_train):
    return ml.run_train(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model):
    ml.run_save(model, MODEL)


@task(name="Chargement du modèle")
def load_task():
    return ml.run_load(MODEL)


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    return ml.run_evaluate(model, x_test, y_test)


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
def train_flow():
    """Préparation des données + entraînement + sauvegarde."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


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
def all_flow(repo_url=None):
    """Pipeline complet : (clone) -> code -> prepare -> train -> save -> evaluate."""
    if repo_url:
        clone_repo(repo_url)
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)
    predict_task(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code", "api"],
        default="all",
    )
    parser.add_argument("--repo-url", default=None, help="URL git à cloner (flow all)")
    args = parser.parse_args()

    if args.flow == "all":
        all_flow(args.repo_url)
    elif args.flow in ("train", "entrainement"):
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "api":
        api_flow()
    else:
        code_flow()
