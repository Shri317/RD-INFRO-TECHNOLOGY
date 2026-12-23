import json

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import DATASETS, MODEL_DIR

SEED = 42

MODELS = {
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [2, 3, 4, 5, 6],
            "clf__min_samples_leaf": [1, 5, 10, 20],
        },
    ),
    "SVM": (
        # SVC has no probabilities of its own, so they are calibrated with a sigmoid
        CalibratedClassifierCV(SVC(), method="sigmoid", cv=5, ensemble=False),
        {
            "clf__estimator__kernel": ["linear", "rbf"],
            "clf__estimator__C": [0.1, 1, 10],
            "clf__estimator__gamma": ["scale", 0.01, 0.1],
        },
    ),
    "Neural Network": (
        MLPClassifier(max_iter=3000, tol=1e-3, n_iter_no_change=20, random_state=SEED),
        {
            "clf__hidden_layer_sizes": [(16,), (32,), (32, 16)],
            "clf__alpha": [0.0001, 0.01, 0.1],
        },
    ),
}


def accuracy_interval(y_true, y_pred, n_boot=2000):
    """95% bootstrap interval for accuracy (the test sets are small)."""
    rng = np.random.default_rng(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append((y_true[idx] == y_pred[idx]).mean())
    low, high = np.percentile(scores, [2.5, 97.5])
    return [round(float(low), 3), round(float(high), 3)]


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "accuracy_95ci": accuracy_interval(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def rounded(d):
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}


def run(name):
    load, make_prep = DATASETS[name]
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    report = {
        "rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 3),
        "baseline_accuracy": round(float(1 - y_test.mean()), 3),
        "models": {},
    }

    best_name, best_cv = None, -1
    for model_name, (clf, grid) in MODELS.items():
        pipe = Pipeline([("prep", make_prep()), ("clf", clf)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)

        result = rounded(evaluate(search.best_estimator_, X_test, y_test))
        result["cv_roc_auc"] = round(float(search.best_score_), 3)
        result["best_params"] = {
            k.replace("clf__estimator__", "").replace("clf__", ""): (list(v) if isinstance(v, tuple) else v)
            for k, v in search.best_params_.items()
        }
        report["models"][model_name] = result

        joblib.dump(search.best_estimator_, MODEL_DIR / f"{name}_{model_name.lower().replace(' ', '_')}.joblib")
        print(f"{name:9s} {model_name:15s} cv_auc={result['cv_roc_auc']:.3f} "
              f"test_acc={result['accuracy']:.3f} f1={result['f1']:.3f} auc={result['roc_auc']:.3f}")

        # pick the default model using cross validation only, never the test set
        if search.best_score_ > best_cv:
            best_name, best_cv = model_name, search.best_score_

    report["default_model"] = best_name

    # which inputs matter most for the default model (measured on the test split)
    best = joblib.load(MODEL_DIR / f"{name}_{best_name.lower().replace(' ', '_')}.joblib")
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=30, random_state=SEED)
    order = np.argsort(imp.importances_mean)[::-1]
    report["importance"] = {X.columns[i]: round(float(imp.importances_mean[i]), 4) for i in order}
    return report


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    out = {"sklearn_version": sklearn.__version__, "seed": SEED}
    for name in DATASETS:
        out[name] = run(name)
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved models and metrics.json")


if __name__ == "__main__":
    main()
