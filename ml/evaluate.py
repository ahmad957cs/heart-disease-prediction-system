import os, sys, json, numpy as np, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import run_preprocessing
from pca_analysis import run_pca
from train_models import train_all
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

def safe_float(v):
    v = float(v)
    if v != v or v == float('inf'): return 1.0
    if v == float('-inf'): return 0.0
    return round(v, 4)

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc  = round(float(accuracy_score(y_test, y_pred)), 4)
    prec = round(float(precision_score(y_test, y_pred, zero_division=0)), 4)
    rec  = round(float(recall_score(y_test, y_pred, zero_division=0)), 4)
    f1   = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
    auc  = round(float(roc_auc_score(y_test, y_prob)), 4)
    cm   = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_data = {
        "fpr": [safe_float(v) for v in fpr],
        "tpr": [safe_float(v) for v in tpr],
        "thresholds": [safe_float(v) for v in thresholds],
    }
    return {
        "model": model_name, "accuracy": acc, "precision": prec,
        "recall": rec, "f1_score": f1, "roc_auc": auc,
        "confusion_matrix": cm, "roc_curve": roc_data,
        "tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1],
    }

def print_comparison_table(results):
    metrics = ["accuracy","precision","recall","f1_score","roc_auc"]
    names   = [r["model"] for r in results]
    col_w   = 22
    print("\n" + "="*(18+col_w*len(names)))
    print("PERFORMANCE COMPARISON TABLE")
    print("="*(18+col_w*len(names)))
    print(f"{'Metric':<18}" + "".join(f"{n:<{col_w}}" for n in names))
    print("-"*(18+col_w*len(names)))
    for m in metrics:
        row = f"{m.replace('_',' ').title():<18}"
        for r in results:
            row += f"{r[m]:<{col_w}}"
        print(row)
    print("="*(18+col_w*len(names)))

def run_evaluation(models, models_pca, X_test, X_test_pca, y_test):
    model_labels = {"lr":"Logistic Regression","rf":"Random Forest","knn":"KNN (k=5)"}
    results_orig = [evaluate_model(models[k], X_test, y_test, label)
                    for k, label in model_labels.items()]
    results_pca  = [evaluate_model(models_pca[k], X_test_pca, y_test, label+" (PCA)")
                    for k, label in model_labels.items()]

    print("\n" + "="*60)
    print("TASK 4: PERFORMANCE EVALUATION")
    print("="*60)
    print("\n--- Original Features ---")
    print_comparison_table(results_orig)
    print("\n--- PCA Features ---")
    print_comparison_table(results_pca)

    best_acc_orig = max(results_orig, key=lambda r: r["accuracy"])
    best_auc_orig = max(results_orig, key=lambda r: r["roc_auc"])
    best_acc_pca  = max(results_pca,  key=lambda r: r["accuracy"])
    best_auc_pca  = max(results_pca,  key=lambda r: r["roc_auc"])

    summary = {
        "original": {
            "results": results_orig,
            "best_accuracy_model": best_acc_orig["model"],
            "best_accuracy_score": best_acc_orig["accuracy"],
            "best_roc_auc_model":  best_auc_orig["model"],
            "best_roc_auc_score":  best_auc_orig["roc_auc"],
        },
        "pca": {
            "results": results_pca,
            "best_accuracy_model": best_acc_pca["model"],
            "best_accuracy_score": best_acc_pca["accuracy"],
            "best_roc_auc_model":  best_auc_pca["model"],
            "best_roc_auc_score":  best_auc_pca["roc_auc"],
        },
        "pca_impact": {
            "rf_acc_orig": next(r["accuracy"] for r in results_orig if "Random" in r["model"]),
            "rf_acc_pca":  next(r["accuracy"] for r in results_pca  if "Random" in r["model"]),
            "lr_acc_orig": next(r["accuracy"] for r in results_orig if "Logistic" in r["model"]),
            "lr_acc_pca":  next(r["accuracy"] for r in results_pca  if "Logistic" in r["model"]),
        }
    }

    with open(os.path.join(OUTPUTS_DIR, "evaluation_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest Accuracy: {best_acc_orig['model']} → {best_acc_orig['accuracy']*100:.2f}%")
    print(f"Best ROC-AUC : {best_auc_orig['model']} → {best_auc_orig['roc_auc']:.4f}")
    print(f"Saved: outputs/evaluation_results.json")
    return summary

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_cols, _, _ = run_preprocessing()
    X_train_pca, X_test_pca, pca, _ = run_pca(X_train, X_test)
    models, models_pca, _ = train_all(X_train, X_test, y_train, y_test, X_train_pca, X_test_pca)
    run_evaluation(models, models_pca, X_test, X_test_pca, y_test)