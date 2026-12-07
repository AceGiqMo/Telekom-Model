"""Repeated-seed baseline model comparison and reporting."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

LOG = logging.getLogger(__name__)
TARGET = "churned"
ID = "subscriber_key"


def _pipeline(model, numeric: list[str], categorical: list[str]) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]), categorical))
    return Pipeline([("features", ColumnTransformer(transformers, remainder="drop")), ("model", model)])


def train_compare(frame: pd.DataFrame, output_dir: Path, seeds: list[int]) -> dict:
    """Fit LightGBM and CatBoost over repeated stratified holdouts."""
    if frame[TARGET].nunique() != 2 or frame[TARGET].value_counts().min() < 2:
        raise ValueError("Training requires at least two rows in each churn class")
    excluded = {ID, TARGET, "churn_date", "label_date", "as_of_date"}
    X = frame.drop(columns=[c for c in excluded if c in frame])
    y = frame[TARGET].astype(int)
    numeric = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows, predictions = [], []
    curve_store = {}
    final_models = {}
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        models = {
            "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, class_weight="balanced", random_state=seed, n_jobs=-1, verbosity=-1),
            "CatBoost": CatBoostClassifier(iterations=350, depth=6, learning_rate=0.04, loss_function="Logloss", eval_metric="AUC", auto_class_weights="Balanced", random_seed=seed, verbose=False, allow_writing_files=False, thread_count=-1),
        }
        for name, estimator in models.items():
            pipe = _pipeline(estimator, numeric, categorical)
            pipe.fit(X_train, y_train)
            probabilities = pipe.predict_proba(X_test)[:, 1]
            predictions.extend({"seed": seed, "model": name, ID: str(subscriber), "actual_churn": int(actual), "churn_probability": float(prob)} for subscriber, actual, prob in zip(frame.loc[X_test.index, ID], y_test, probabilities))
            row = {"seed": seed, "model": name, "roc_auc": roc_auc_score(y_test, probabilities), "average_precision": average_precision_score(y_test, probabilities), "brier_score": brier_score_loss(y_test, probabilities), "precision_at_0_5": precision_score(y_test, probabilities >= 0.5, zero_division=0), "recall_at_0_5": recall_score(y_test, probabilities >= 0.5, zero_division=0), "f1_at_0_5": f1_score(y_test, probabilities >= 0.5, zero_division=0), "train_rows": len(X_train), "test_rows": len(X_test), "churn_rate_test": float(y_test.mean())}
            metrics_rows.append(row)
            curve_store.setdefault(name, []).append((y_test.to_numpy(), probabilities))
            final_models[name] = pipe
            LOG.info("seed=%s model=%s roc_auc=%.4f average_precision=%.4f", seed, name, row["roc_auc"], row["average_precision"])

    per_seed = pd.DataFrame(metrics_rows)
    per_seed.to_csv(output_dir / "metrics_by_seed.csv", index=False)
    pd.DataFrame(predictions).to_csv(output_dir / "holdout_predictions.csv", index=False)
    grouped = per_seed.groupby("model").agg({c: ["mean", "std"] for c in per_seed.select_dtypes(include=np.number).columns if c != "seed"})
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    comparison = grouped.reset_index().sort_values("roc_auc_mean", ascending=False)
    n_runs = max(1, len(seeds))
    for metric in ("roc_auc", "average_precision", "brier_score", "precision_at_0_5", "recall_at_0_5", "f1_at_0_5"):
        standard_error = comparison[f"{metric}_std"].fillna(0) / np.sqrt(n_runs)
        comparison[f"{metric}_ci95_low"] = comparison[f"{metric}_mean"] - 1.96 * standard_error
        comparison[f"{metric}_ci95_high"] = comparison[f"{metric}_mean"] + 1.96 * standard_error
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_curves(curve_store, figures_dir / "roc_pr_curves.png")
    for name, pipe in final_models.items():
        joblib.dump(pipe, output_dir / f"{name.lower()}_pipeline.joblib")
    _write_importance(final_models, numeric, categorical, output_dir / "feature_importance.csv")
    with mlflow.start_run(run_name="telekom-churn-model-comparison"):
        mlflow.log_params({"seeds": ",".join(map(str, seeds)), "feature_count": int(X.shape[1]), "target": TARGET, "split": "repeated stratified random holdout (proxy label; no dates available)"})
        for _, row in comparison.iterrows():
            mlflow.log_metrics({f"{row.model}_{m}_mean": float(row[f"{m}_mean"]) for m in ("roc_auc", "average_precision", "brier_score", "f1_at_0_5")})
        mlflow.log_artifacts(str(output_dir))
    return {"comparison": comparison, "metrics": per_seed}


def _write_importance(models: dict, numeric: list[str], categorical: list[str], path: Path) -> None:
    rows = []
    for name, pipe in models.items():
        transformed = pipe.named_steps["features"].get_feature_names_out()
        importance = getattr(pipe.named_steps["model"], "feature_importances_", None)
        if importance is not None:
            rows.extend({"model": name, "feature": str(feature), "importance": float(value)} for feature, value in zip(transformed, importance))
    pd.DataFrame(rows).sort_values(["model", "importance"], ascending=[True, False]).to_csv(path, index=False)


def _plot_curves(curves: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, runs in curves.items():
        tprs, precisions = [], []
        for truth, probability in runs:
            fpr, tpr, _ = roc_curve(truth, probability)
            precision, recall, _ = precision_recall_curve(truth, probability)
            tprs.append(np.interp(np.linspace(0, 1, 101), fpr, tpr))
            precisions.append(np.interp(np.linspace(0, 1, 101), recall[::-1], precision[::-1]))
        axes[0].plot(np.linspace(0, 1, 101), np.mean(tprs, axis=0), label=name)
        axes[1].plot(np.linspace(0, 1, 101), np.mean(precisions, axis=0), label=name)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set(title="ROC curve (mean across seeds)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curve (mean across seeds)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

