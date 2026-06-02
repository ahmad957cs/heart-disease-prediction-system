"""
train_models.py
Task 3: Classification Models with Hyperparameter Tuning
"""

import os
import sys
import json
import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_preprocessing
from pca_analysis import run_pca

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def tune_logistic_regression(X_train, y_train):
    param_grid = {
        "C": [0.1, 1, 10],
        "solver": ["lbfgs"],
        "max_iter": [1000],
        "penalty": ["l2"],
    }
    base = LogisticRegression(random_state=42)
    gs = GridSearchCV(base, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"  [LR]  Best params : {gs.best_params_}  CV-AUC={gs.best_score_:.4f}")
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def tune_random_forest(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt"],
    }
    base = RandomForestClassifier(random_state=42)
    gs = GridSearchCV(base, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"  [RF]  Best params : {gs.best_params_}  CV-AUC={gs.best_score_:.4f}")
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def tune_knn(X_train, y_train):
    param_grid = {
        "n_neighbors": [5],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    }
    base = KNeighborsClassifier()
    gs = GridSearchCV(base, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"  [KNN] Best params : {gs.best_params_}  CV-AUC={gs.best_score_:.4f}")
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def train_all(X_train, X_test, y_train, y_test,
              X_train_pca, X_test_pca):

    print("\n" + "=" * 60)
    print("TASK 3: TRAINING MODELS (with Hyperparameter Tuning)")
    print("=" * 60)

    training_info = {}

    print("\n[Original Features]")
    lr,  lr_params,  lr_cv  = tune_logistic_regression(X_train, y_train)
    rf,  rf_params,  rf_cv  = tune_random_forest(X_train, y_train)
    knn, knn_params, knn_cv = tune_knn(X_train, y_train)

    joblib.dump(lr,  os.path.join(MODELS_DIR, "lr_model.pkl"))
    joblib.dump(rf,  os.path.join(MODELS_DIR, "rf_model.pkl"))
    joblib.dump(knn, os.path.join(MODELS_DIR, "knn_model.pkl"))

    training_info["original"] = {
        "lr":  {"best_params": lr_params,  "cv_auc": round(lr_cv, 4)},
        "rf":  {"best_params": rf_params,  "cv_auc": round(rf_cv, 4)},
        "knn": {"best_params": knn_params, "cv_auc": round(knn_cv, 4)},
    }

    print("\n[PCA Features]")
    lr_pca,  lr_pca_params,  lr_pca_cv  = tune_logistic_regression(X_train_pca, y_train)
    rf_pca,  rf_pca_params,  rf_pca_cv  = tune_random_forest(X_train_pca, y_train)
    knn_pca, knn_pca_params, knn_pca_cv = tune_knn(X_train_pca, y_train)

    joblib.dump(lr_pca,  os.path.join(MODELS_DIR, "lr_pca_model.pkl"))
    joblib.dump(rf_pca,  os.path.join(MODELS_DIR, "rf_pca_model.pkl"))
    joblib.dump(knn_pca, os.path.join(MODELS_DIR, "knn_pca_model.pkl"))

    training_info["pca"] = {
        "lr":  {"best_params": lr_pca_params,  "cv_auc": round(lr_pca_cv, 4)},
        "rf":  {"best_params": rf_pca_params,  "cv_auc": round(rf_pca_cv, 4)},
        "knn": {"best_params": knn_pca_params, "cv_auc": round(knn_pca_cv, 4)},
    }

    with open(os.path.join(OUTPUTS_DIR, "training_info.json"), "w") as f:
        json.dump(training_info, f, indent=2, default=str)

    print("\nModels saved to models/")
    print("Training info saved to outputs/training_info.json")

    models     = {"lr": lr,      "rf": rf,      "knn": knn}
    models_pca = {"lr": lr_pca,  "rf": rf_pca,  "knn": knn_pca}
    return models, models_pca, training_info


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_cols, _, _ = run_preprocessing()
    X_train_pca, X_test_pca, pca, _ = run_pca(X_train, X_test)
    train_all(X_train, X_test, y_train, y_test, X_train_pca, X_test_pca)