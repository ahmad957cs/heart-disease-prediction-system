"""
pca_analysis.py
Task 2: Dimensionality Reduction using PCA
- Apply PCA retaining at least 95% variance
- Report number of selected components, explained variance ratio
"""

import os
import sys
import numpy as np
import json
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_preprocessing

from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


def run_pca(X_train, X_test, variance_threshold=0.95):
    """Apply PCA retaining given variance threshold."""

    # First fit full PCA to see cumulative variance
    pca_full = PCA(random_state=42)
    pca_full.fit(X_train)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

    # Number of components to retain threshold
    n_components = int(np.argmax(cumulative_variance >= variance_threshold) + 1)

    # Fit final PCA
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # Save PCA model
    joblib.dump(pca, os.path.join(MODELS_DIR, "pca.pkl"))

    # Build report
    explained_ratios = [round(float(v), 6) for v in pca.explained_variance_ratio_]
    cumulative_pca = [round(float(v), 6) for v in np.cumsum(pca.explained_variance_ratio_)]
    full_ratios = [round(float(v), 6) for v in pca_full.explained_variance_ratio_]
    full_cumulative = [round(float(v), 6) for v in cumulative_variance]

    pca_report = {
        "n_components_selected": n_components,
        "n_original_features": int(X_train.shape[1]),
        "variance_threshold": variance_threshold,
        "variance_retained": round(float(np.sum(pca.explained_variance_ratio_)), 6),
        "train_shape_original": list(X_train.shape),
        "train_shape_pca": list(X_train_pca.shape),
        "test_shape_original": list(X_test.shape),
        "test_shape_pca": list(X_test_pca.shape),
        "explained_variance_ratio": explained_ratios,
        "cumulative_variance": cumulative_pca,
        "full_explained_variance_ratio": full_ratios,
        "full_cumulative_variance": full_cumulative,
        "eigenvalues": [round(float(v), 6) for v in pca.explained_variance_],
    }

    with open(os.path.join(OUTPUTS_DIR, "pca_report.json"), "w") as f:
        json.dump(pca_report, f, indent=2)

    print("=" * 60)
    print("TASK 2: PCA DIMENSIONALITY REDUCTION")
    print("=" * 60)
    print(f"Original Features    : {X_train.shape[1]}")
    print(f"Selected Components  : {n_components}")
    print(f"Variance Retained    : {pca_report['variance_retained']*100:.2f}%")
    print(f"Train shape (PCA)    : {X_train_pca.shape}")
    print(f"Test  shape (PCA)    : {X_test_pca.shape}")
    print("Explained Variance Ratio per Component:")
    for i, (r, c) in enumerate(zip(explained_ratios, cumulative_pca)):
        print(f"  PC{i+1:02d}: {r*100:6.2f}%  (Cumulative: {c*100:6.2f}%)")
    print(f"PCA model saved: models/pca.pkl")
    print(f"Report saved   : outputs/pca_report.json")

    return X_train_pca, X_test_pca, pca, pca_report


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_cols, _, _ = run_preprocessing()
    run_pca(X_train, X_test)