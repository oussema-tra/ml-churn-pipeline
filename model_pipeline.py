"""Pipeline ML modulaire pour la prédiction du churn (Churn_Modelling.csv)."""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"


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


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    if len(x_train) == 0 or len(x_train) != len(y_train):
        raise ValueError("x_train et y_train doivent être non vides et de même taille.")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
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
