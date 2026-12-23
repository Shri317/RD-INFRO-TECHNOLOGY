"""Tests for the data cleaning, saved models and reported results.

Author: Shriyansh
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (DIABETES_FEATURES, DIABETES_ZERO_MISSING, HEART_FEATURES, MODEL_DIR,
                    load_diabetes, load_heart)

MODEL_NAMES = ["decision_tree", "svm", "neural_network"]
METRICS = json.load(open(MODEL_DIR / "metrics.json"))


def model_file(dataset, name):
    return MODEL_DIR / f"{dataset}_{name}.joblib"


# ---------- data ----------

def test_heart_data_shape_and_labels():
    X, y = load_heart()
    assert X.shape == (303, 13)
    assert list(X.columns) == HEART_FEATURES
    assert set(y.unique()) == {0, 1}
    # 138 patients have the disease in the original data (the csv target is flipped)
    assert y.sum() == 138


def test_heart_invalid_codes_become_missing():
    X, _ = load_heart()
    assert X["ca"].max() <= 3
    assert X["ca"].isna().sum() == 5
    assert X["thal"].isna().sum() == 2
    assert not (X["thal"] == 0).any()


def test_diabetes_data_shape_and_zero_handling():
    X, y = load_diabetes()
    assert X.shape == (768, 8)
    assert list(X.columns) == DIABETES_FEATURES
    assert y.sum() == 268
    for col in DIABETES_ZERO_MISSING:
        assert not (X[col] == 0).any()
    assert X["Insulin"].isna().sum() == 374
    # pregnancies can really be zero, so it must be left alone
    assert (X["Pregnancies"] == 0).sum() == 111


# ---------- saved models ----------

@pytest.mark.parametrize("dataset", ["heart", "diabetes"])
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_give_valid_probabilities(dataset, name):
    X, _ = load_heart() if dataset == "heart" else load_diabetes()
    proba = joblib.load(model_file(dataset, name)).predict_proba(X.head(25))
    assert proba.shape == (25, 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1)


def test_models_handle_missing_inputs():
    X, _ = load_diabetes()
    row = X.head(1).copy()
    row[["Insulin", "SkinThickness"]] = np.nan
    for name in MODEL_NAMES:
        p = joblib.load(model_file("diabetes", name)).predict_proba(row)[0, 1]
        assert 0 <= p <= 1


# ---------- reported results ----------

@pytest.mark.parametrize("dataset", ["heart", "diabetes"])
def test_reported_accuracy_matches_saved_models(dataset):
    """Recompute the test accuracy from the saved models and compare with metrics.json."""
    X, y = load_heart() if dataset == "heart" else load_diabetes()
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=METRICS["seed"])
    for name in MODEL_NAMES:
        model = joblib.load(model_file(dataset, name))
        acc = accuracy_score(y_test, model.predict(X_test))
        reported = METRICS[dataset]["models"][name.replace("_", " ").title().replace("Svm", "SVM")]["accuracy"]
        assert acc == pytest.approx(reported, abs=0.001)


@pytest.mark.parametrize("dataset", ["heart", "diabetes"])
def test_models_beat_the_baseline(dataset):
    info = METRICS[dataset]
    for model_name, result in info["models"].items():
        assert result["roc_auc"] > 0.75, model_name
    default = info["models"][info["default_model"]]
    assert default["accuracy"] > info["baseline_accuracy"]


# ---------- sanity checks on predictions ----------

def test_high_risk_heart_profile_scores_above_low_risk_profile():
    low = dict(age=40, sex=0, cp=1, trestbps=115, chol=190, fbs=0, restecg=1,
               thalach=175, exang=0, oldpeak=0.0, slope=2, ca=0, thal=2)
    high = dict(age=64, sex=1, cp=0, trestbps=150, chol=290, fbs=1, restecg=0,
                thalach=110, exang=1, oldpeak=3.0, slope=1, ca=3, thal=3)
    rows = pd.DataFrame([low, high])[HEART_FEATURES].astype(float)
    for name in MODEL_NAMES:
        p = joblib.load(model_file("heart", name)).predict_proba(rows)[:, 1]
        assert p[1] > p[0], name


def test_high_risk_diabetes_profile_scores_above_low_risk_profile():
    low = dict(Pregnancies=1, Glucose=85, BloodPressure=66, SkinThickness=20, Insulin=80,
               BMI=22.0, DiabetesPedigreeFunction=0.2, Age=23)
    high = dict(Pregnancies=8, Glucose=185, BloodPressure=90, SkinThickness=40, Insulin=250,
                BMI=41.0, DiabetesPedigreeFunction=1.2, Age=50)
    rows = pd.DataFrame([low, high])[DIABETES_FEATURES].astype(float)
    for name in MODEL_NAMES:
        p = joblib.load(model_file("diabetes", name)).predict_proba(rows)[:, 1]
        assert p[1] > p[0], name
