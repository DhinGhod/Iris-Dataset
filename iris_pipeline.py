"""Train an Iris classification model using scikit-learn and compute comprehensive evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    jaccard_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
    zero_one_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "iris_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Return candidate scikit-learn classification pipelines."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Support Vector Machine (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", random_state=random_state),
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=150, random_state=random_state)),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute aggregate, per-class, confusion matrix, and curve metrics."""
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    total_samples = int(cm.sum())
    per_class: dict[str, dict[str, float | int]] = {}
    roc_curves: dict[str, dict[str, list[float] | float]] = {}
    pr_curves: dict[str, dict[str, list[float] | float]] = {}

    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total_samples - (tp + fp + fn))

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr_val = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        fpr_arr, tpr_arr, _ = roc_curve(y_true_bin[:, idx], y_proba[:, idx])
        prec_arr, rec_arr, _ = precision_recall_curve(y_true_bin[:, idx], y_proba[:, idx])
        class_roc_auc = float(roc_auc_score(y_true_bin[:, idx], y_proba[:, idx]))
        class_pr_auc = float(average_precision_score(y_true_bin[:, idx], y_proba[:, idx]))
        class_brier = float(brier_score_loss(y_true_bin[:, idx], y_proba[:, idx]))

        per_class[name] = {
            "precision": round(float(report_dict[name]["precision"]), 6),
            "recall": round(float(report_dict[name]["recall"]), 6),
            "f1_score": round(float(report_dict[name]["f1-score"]), 6),
            "specificity": round(float(specificity), 6),
            "false_positive_rate": round(float(fpr_val), 6),
            "false_negative_rate": round(float(fnr_val), 6),
            "roc_auc_ovr": round(class_roc_auc, 6),
            "pr_auc_ovr": round(class_pr_auc, 6),
            "brier_score_ovr": round(class_brier, 6),
            "support": int(report_dict[name]["support"]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

        roc_curves[name] = {
            "fpr": [round(float(v), 6) for v in fpr_arr],
            "tpr": [round(float(v), 6) for v in tpr_arr],
            "auc": round(class_roc_auc, 6),
        }
        pr_curves[name] = {
            "precision": [round(float(v), 6) for v in prec_arr],
            "recall": [round(float(v), 6) for v in rec_arr],
            "average_precision": round(class_pr_auc, 6),
        }

    aggregate = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "top_2_accuracy": round(float(top_k_accuracy_score(y_true, y_proba, k=2)), 6),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "precision_micro": round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 6),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "recall_micro": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 6),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "f1_micro": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 6),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "jaccard_macro": round(float(jaccard_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "jaccard_micro": round(float(jaccard_score(y_true, y_pred, average="micro", zero_division=0)), 6),
        "jaccard_weighted": round(float(jaccard_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "matthews_corrcoef": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 6),
        "log_loss": round(float(log_loss(y_true, y_proba)), 6),
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 6),
        "zero_one_loss": round(float(zero_one_loss(y_true, y_pred)), 6),
        "roc_auc_ovr_macro": round(float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")), 6),
        "roc_auc_ovr_weighted": round(float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")), 6),
        "roc_auc_ovo_macro": round(float(roc_auc_score(y_true, y_proba, multi_class="ovo", average="macro")), 6),
        "roc_auc_ovo_weighted": round(float(roc_auc_score(y_true, y_proba, multi_class="ovo", average="weighted")), 6),
        "pr_auc_macro": round(float(average_precision_score(y_true_bin, y_proba, average="macro")), 6),
        "pr_auc_weighted": round(float(average_precision_score(y_true_bin, y_proba, average="weighted")), 6),
        "brier_score_macro_ovr": round(
            float(np.mean([per_class[name]["brier_score_ovr"] for name in class_names])), 6
        ),
    }

    return {
        "aggregate": aggregate,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "classification_report_text": classification_report(
            y_true, y_pred, target_names=class_names, digits=4, zero_division=0
        ),
    }


def evaluate_cross_validation(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Run Stratified K-Fold cross-validation and summarize mean/std metrics."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
        "neg_log_loss": "neg_log_loss",
    }
    results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False)

    summary: dict[str, dict[str, float]] = {}
    for metric_name in scoring:
        scores = results[f"test_{metric_name}"]
        if metric_name == "neg_log_loss":
            scores = -scores
            out_name = "log_loss"
        else:
            out_name = metric_name
        summary[out_name] = {
            "mean": round(float(np.mean(scores)), 6),
            "std": round(float(np.std(scores)), 6),
            "folds": [round(float(s), 6) for s in scores],
        }
    return summary


def train_and_evaluate(
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load sklearn Iris dataset, benchmark candidate models, select the best, and optionally save artifacts."""
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = list(iris.feature_names)
    class_names = list(iris.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    candidates = build_candidate_models(random_state=random_state)
    benchmark: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}

    for model_name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)
        test_metrics = compute_all_metrics(y_test, y_pred, y_proba, class_names)
        cv_metrics = evaluate_cross_validation(pipeline, X, y, n_splits=5, random_state=random_state)

        trained_models[model_name] = pipeline
        benchmark.append(
            {
                "name": model_name,
                "test_accuracy": test_metrics["aggregate"]["accuracy"],
                "test_f1_macro": test_metrics["aggregate"]["f1_macro"],
                "test_log_loss": test_metrics["aggregate"]["log_loss"],
                "test_roc_auc_ovr_macro": test_metrics["aggregate"]["roc_auc_ovr_macro"],
                "cv_accuracy_mean": cv_metrics["accuracy"]["mean"],
                "cv_accuracy_std": cv_metrics["accuracy"]["std"],
                "cv_log_loss_mean": cv_metrics["log_loss"]["mean"],
                "test_metrics": test_metrics,
                "cv_metrics": cv_metrics,
            }
        )

    # Select best model by highest 5-fold CV accuracy, then lowest CV log loss
    best_entry = max(
        benchmark,
        key=lambda item: (item["cv_accuracy_mean"], -item["cv_log_loss_mean"]),
    )
    best_name = best_entry["name"]
    best_model = trained_models[best_name]

    # Compute feature stats and sample presets for the web app
    feature_stats = {}
    for idx, feat in enumerate(feature_names):
        col = X[:, idx]
        feature_stats[feat] = {
            "min": round(float(col.min()), 2),
            "max": round(float(col.max()), 2),
            "mean": round(float(col.mean()), 2),
            "std": round(float(col.std()), 2),
        }

    sample_presets = {}
    for idx, cls_name in enumerate(class_names):
        cls_rows = X[y == idx]
        sample_presets[cls_name] = [round(float(v), 2) for v in cls_rows[0]]

    payload = {
        "dataset": {
            "name": "sklearn.datasets.load_iris",
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "test_size": test_size,
            "random_state": random_state,
            "feature_names": feature_names,
            "class_names": class_names,
            "feature_stats": feature_stats,
            "sample_presets": sample_presets,
        },
        "selected_model": best_name,
        "selected_model_test_metrics": best_entry["test_metrics"],
        "selected_model_cv_metrics": best_entry["cv_metrics"],
        "all_models_metrics": {
            entry["name"]: {
                "test_metrics": entry["test_metrics"],
                "cv_metrics": entry["cv_metrics"],
            }
            for entry in benchmark
        },
        "model_comparison": [
            {
                "name": entry["name"],
                "test_accuracy": entry["test_accuracy"],
                "test_f1_macro": entry["test_f1_macro"],
                "test_log_loss": entry["test_log_loss"],
                "test_roc_auc_ovr_macro": entry["test_roc_auc_ovr_macro"],
                "cv_accuracy_mean": entry["cv_accuracy_mean"],
                "cv_accuracy_std": entry["cv_accuracy_std"],
                "cv_log_loss_mean": entry["cv_log_loss_mean"],
            }
            for entry in benchmark
        ],
    }

    bundle = {
        "model": best_model,
        "all_models": trained_models,
        "feature_names": feature_names,
        "class_names": class_names,
        "selected_model_name": best_name,
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return bundle, payload


def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load saved model bundle and metrics, falling back to in-memory training if needed."""
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            return bundle, metrics
        except Exception:
            pass
    try:
        return train_and_evaluate(save_artifacts=True)
    except OSError:
        return train_and_evaluate(save_artifacts=False)


if __name__ == "__main__":
    _, summary = train_and_evaluate(save_artifacts=True)
    print(f"Selected Best Model: {summary['selected_model']}")
    print("\n--- Aggregate Test Metrics ---")
    for k, v in summary["selected_model_test_metrics"]["aggregate"].items():
        print(f"  {k:24s}: {v}")
    print("\n--- 5-Fold Stratified CV Metrics ---")
    for k, v in summary["selected_model_cv_metrics"].items():
        print(f"  {k:24s}: {v['mean']:.6f} +/- {v['std']:.6f}")
    print("\n--- Classification Report (Test Split) ---")
    print(summary["selected_model_test_metrics"]["classification_report_text"])
    print("Confusion Matrix:", summary["selected_model_test_metrics"]["confusion_matrix"])
