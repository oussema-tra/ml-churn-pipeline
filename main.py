"""Point d'entrée : fonctions d'étapes réutilisables + exécution via CLI."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

# Exemple du notebook (client qui quitte la banque ou non)
SAMPLE = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]


def run_prepare(data_path="Churn_Modelling.csv"):
    """Prépare les données et retourne x_train, x_test, y_train, y_test."""
    return prepare_data(data_path)


def run_train(x_train, y_train):
    """Entraîne le modèle et le retourne."""
    return train_model(x_train, y_train)


def run_save(model, model_path="classifier.joblib"):
    """Sauvegarde le modèle."""
    save_model(model, model_path)


def run_load(model_path="classifier.joblib"):
    """Charge le modèle sauvegardé."""
    return load_model(model_path)


def run_evaluate(model, x_test, y_test):
    """Évalue le modèle et retourne l'accuracy."""
    return evaluate_model(model, x_test, y_test)


def run_predict(model, features=None):
    """Prédit sur un exemple (par défaut celui du notebook)."""
    result = predict(model, features or SAMPLE)
    print(f"Prédiction : {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Chemin du CSV")
    parser.add_argument("--model", default="classifier.joblib", help="Chemin du modèle")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner et sauvegarder")
    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle sauvegardé")
    parser.add_argument("--predict", action="store_true", help="Prédire sur un exemple")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.predict):
        parser.print_help()
        return

    x_train, x_test, y_train, y_test = run_prepare(args.data)
    if args.prepare:
        print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")
    if args.train:
        run_save(run_train(x_train, y_train), args.model)
    if args.evaluate:
        run_evaluate(run_load(args.model), x_test, y_test)
    if args.predict:
        run_predict(run_load(args.model))


if __name__ == "__main__":
    main()
