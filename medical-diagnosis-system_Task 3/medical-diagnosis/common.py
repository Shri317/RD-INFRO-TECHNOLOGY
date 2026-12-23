from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

HEART_NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
HEART_CATEGORICAL = ["cp", "restecg", "slope", "thal"]
HEART_BINARY = ["sex", "fbs", "exang"]
HEART_FEATURES = HEART_NUMERIC + HEART_CATEGORICAL + HEART_BINARY

DIABETES_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
# a zero in these columns is not a real measurement, it means "missing"
DIABETES_ZERO_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_heart():
    """Cleveland heart disease data. Returns X and y (y = 1 means disease)."""
    df = pd.read_csv(DATA_DIR / "heart.csv")
    # in this csv the target is flipped: 1 = no disease, 0 = disease
    y = 1 - df["target"]
    X = df.drop(columns="target").astype(float)
    # ca = 4 and thal = 0 are not valid codes, they stand for missing values
    X.loc[X["ca"] == 4, "ca"] = np.nan
    X.loc[X["thal"] == 0, "thal"] = np.nan
    return X[HEART_FEATURES], y


def load_diabetes():
    """Pima Indians diabetes data. Returns X and y (y = 1 means diabetic)."""
    df = pd.read_csv(DATA_DIR / "diabetes.csv")
    X = df.drop(columns="Outcome").astype(float)
    for col in DIABETES_ZERO_MISSING:
        X[col] = X[col].replace(0, np.nan)
    return X[DIABETES_FEATURES], df["Outcome"]


def heart_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, HEART_NUMERIC),
        ("cat", categorical, HEART_CATEGORICAL),
        ("bin", "passthrough", HEART_BINARY),
    ])


def diabetes_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("num", numeric, DIABETES_FEATURES)])


DATASETS = {
    "heart": (load_heart, heart_preprocessor),
    "diabetes": (load_diabetes, diabetes_preprocessor),
}
