"""
train.py
--------
Phase 3 training pipeline for hospital readmission prediction.

What this does:
  1. Loads features from the SQLite feature store
  2. Splits into train/test
  3. Trains XGBoost and Logistic Regression
  4. Logs all params, metrics, and model artifacts to MLflow
  5. Promotes the best model (by recall) to the MLflow Model Registry

Usage:
    python train.py

Then view results:
    mlflow ui
    (open http://127.0.0.1:5000)
"""

import warnings
warnings.filterwarnings("ignore")

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from feature_store import fetch_features, get_latest_version

# ── Config ────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME = "hospital_readmission"
TARGET_COL = "readmitted"
TEST_SIZE = 0.2
RANDOM_STATE = 42
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"  # local SQLite backend


# ── Helpers ───────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def log_model_run(
    model,
    model_name: str,
    params: dict,
    metrics: dict,
    X_train,
    feature_version_id: int,
    flavor,  # mlflow.sklearn or mlflow.xgboost
):
    """Log a single model run to MLflow and return the run_id."""
    with mlflow.start_run(run_name=model_name) as run:
        # Tags
        mlflow.set_tag("model_type", model_name)
        mlflow.set_tag("feature_version_id", str(feature_version_id))

        # Params + metrics
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # Model artifact
        flavor.log_model(model, artifact_path="model")

        run_id = run.info.run_id
        print(f"\n  [{model_name}] run_id: {run_id}")
        for k, v in metrics.items():
            print(f"    {k}: {v:.4f}")

    return run_id


def promote_best_model(results: list[dict], experiment_name: str):
    """
    Register the model with the best recall in the MLflow Model Registry
    and transition it to 'Production'.
    """
    best = max(results, key=lambda r: r["metrics"]["recall"])
    print(f"\n  Best model: {best['name']} (recall={best['metrics']['recall']:.4f})")

    model_uri = f"runs:/{best['run_id']}/model"
    reg = mlflow.register_model(model_uri=model_uri, name=experiment_name)

    client = mlflow.tracking.MlflowClient()
    client.transition_model_version_stage(
        name=experiment_name,
        version=reg.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"  Registered as '{experiment_name}' version {reg.version} → Production")
    return best


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # 1. Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"Experiment: {EXPERIMENT_NAME}")

    # 2. Load features from store
    print("\n── Loading features from store ──")
    version = get_latest_version()
    if version is None:
        raise RuntimeError(
            "Feature store is empty. Run: python feature_store.py --csv your_file.csv"
        )
    print(f"  Using feature store version_id={int(version['version_id'])}, "
          f"loaded at {version['loaded_at']}")

    df, meta = fetch_features()
    feature_version_id = int(meta["version_id"])

    # 3. Split features / target
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    pos = y.sum()
    neg = len(y) - pos
    imbalance_ratio = neg / pos
    print(f"\n  Rows: {len(df):,} | Features: {X.shape[1]}")
    print(f"  Class balance — 0: {neg:,} | 1: {pos:,} | ratio: {imbalance_ratio:.1f}:1")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 4. Scale features for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []

    # ── Model 1: XGBoost ──────────────────────────────────────────────────────
    print("\n── Training XGBoost ──")
    xgb_params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "scale_pos_weight": imbalance_ratio,  # handles class imbalance
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    xgb = XGBClassifier(**xgb_params)
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    xgb_pred = xgb.predict(X_test)
    xgb_prob = xgb.predict_proba(X_test)[:, 1]
    xgb_metrics = compute_metrics(y_test, xgb_pred, xgb_prob)

    print(classification_report(y_test, xgb_pred, target_names=["No Readmit", "Readmit"]))

    xgb_run_id = log_model_run(
        model=xgb,
        model_name="XGBoost",
        params={k: v for k, v in xgb_params.items() if k not in ("use_label_encoder",)},
        metrics=xgb_metrics,
        X_train=X_train,
        feature_version_id=feature_version_id,
        flavor=mlflow.xgboost,
    )
    results.append({"name": "XGBoost", "run_id": xgb_run_id, "metrics": xgb_metrics})

    # ── Model 2: Logistic Regression ──────────────────────────────────────────
    print("\n── Training Logistic Regression ──")
    lr_params = {
        "C": 0.1,
        "max_iter": 1000,
        "class_weight": "balanced",  # handles class imbalance
        "solver": "lbfgs",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    lr = LogisticRegression(**lr_params)
    lr.fit(X_train_scaled, y_train)

    lr_pred = lr.predict(X_test_scaled)
    lr_prob = lr.predict_proba(X_test_scaled)[:, 1]
    lr_metrics = compute_metrics(y_test, lr_pred, lr_prob)

    print(classification_report(y_test, lr_pred, target_names=["No Readmit", "Readmit"]))

    lr_run_id = log_model_run(
        model=lr,
        model_name="LogisticRegression",
        params=lr_params,
        metrics=lr_metrics,
        X_train=X_train_scaled,
        feature_version_id=feature_version_id,
        flavor=mlflow.sklearn,
    )
    results.append({"name": "LogisticRegression", "run_id": lr_run_id, "metrics": lr_metrics})

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n── Results Summary ──")
    print(f"{'Model':<25} {'Recall':>8} {'Precision':>10} {'F1':>8} {'ROC-AUC':>9}")
    print("-" * 65)
    for r in results:
        m = r["metrics"]
        print(
            f"{r['name']:<25} {m['recall']:>8.4f} {m['precision']:>10.4f} "
            f"{m['f1']:>8.4f} {m['roc_auc']:>9.4f}"
        )

    # ── Promote best model ────────────────────────────────────────────────────
    print("\n── Promoting Best Model ──")
    promote_best_model(results, EXPERIMENT_NAME)

    print("\n✓ Phase 3 complete.")
    print("  View runs: mlflow ui  →  http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
