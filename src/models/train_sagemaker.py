"""Kerangka skrip training SageMaker & lokal yang terhubung ke T3 (build_features.py).

Dapat dijalankan di:
1) Lokal:
   python -m src.models.train_sagemaker --train-dir data/processed --model-dir models --output-dir models
2) Container SageMaker Training Job (otomatis membaca env SM_CHANNEL_TRAIN & SM_MODEL_DIR).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.features.build_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    categorical_indices,
)


def time_ordered_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split berdasarkan urutan waktu pada level order_id (1 baris = 1 order_id, tidak terpecah)."""
    ordered = df.sort_values(["order_date", "order_id"], kind="stable").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_fraction))
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def predict_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Baseline median per shipping_mode + aturan Same Day (jam < 12 -> 0, >= 12 -> 1)."""
    mode_medians = train_df.groupby("shipping_mode")[TARGET].median().to_dict()
    preds = test_df["shipping_mode"].map(mode_medians).fillna(train_df[TARGET].median()).to_numpy(dtype=float)
    same_day_mask = (test_df["shipping_mode"] == "Same Day").to_numpy()
    is_afternoon = (test_df["order_hour"] >= 12).to_numpy()
    preds[same_day_mask] = np.where(is_afternoon[same_day_mask], 1.0, 0.0)
    return preds


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
    }


def train_and_compare(
    features_path: Path,
    model_dir: Path,
    output_dir: Path,
    test_fraction: float = 0.2,
    min_mae_improvement: float = 0.02,
) -> dict:
    """Latih baseline + 3 model kandidat dan evaluasi Champion/Challenger berdasarkan MAE."""
    df = pd.read_parquet(features_path)
    train_df, test_df = time_ordered_split(df, test_fraction=test_fraction)

    feat_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X_train, y_train = train_df[feat_cols], train_df[TARGET].to_numpy()
    X_test, y_test = test_df[feat_cols], test_df[TARGET].to_numpy()

    results: dict[str, dict[str, float]] = {}
    base_pred = predict_baseline(train_df, test_df)
    results["baseline_mode_noon"] = eval_metrics(y_test, base_pred)

    candidates = {
        "linear": Pipeline([
            ("prep", build_preprocessor("linear")),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor("random_forest")),
            ("model", RandomForestRegressor(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42)),
        ]),
        "lightgbm": Pipeline([
            ("prep", build_preprocessor("lightgbm")),
            ("model", LGBMRegressor(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1)),
        ]),
    }

    trained_pipes = {}
    for name, pipe in candidates.items():
        if name == "lightgbm":
            pipe.fit(X_train, y_train, model__categorical_feature=categorical_indices())
        else:
            pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = eval_metrics(y_test, pred)
        trained_pipes[name] = pipe

    best_model_name = min(candidates.keys(), key=lambda k: results[k]["mae"])
    best_mae = results[best_model_name]["mae"]
    baseline_mae = results["baseline_mode_noon"]["mae"]
    promote = best_mae <= (baseline_mae - min_mae_improvement)

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Simpan model terbaik sebagai artefak SageMaker (/opt/ml/model/model.joblib)
    joblib.dump(trained_pipes[best_model_name], model_dir / "model.joblib")

    report = {
        "n_train_orders": len(train_df),
        "n_test_orders": len(test_df),
        "best_challenger": best_model_name,
        "promote_vs_baseline": promote,
        "min_mae_improvement": min_mae_improvement,
        "metrics": results,
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Training & evaluasi SageMaker/Lokal")
    p.add_argument("--train-dir", default=os.getenv("SM_CHANNEL_TRAIN", "data/processed"))
    p.add_argument("--model-dir", default=os.getenv("SM_MODEL_DIR", "models"))
    p.add_argument("--output-dir", default=os.getenv("SM_OUTPUT_DATA_DIR", "models"))
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--min_mae_improvement", type=float, default=0.02)
    args = p.parse_args(argv)

    features_path = Path(args.train_dir) / "features.parquet"
    report = train_and_compare(
        features_path=features_path,
        model_dir=Path(args.model_dir),
        output_dir=Path(args.output_dir),
        test_fraction=args.test_fraction,
        min_mae_improvement=args.min_mae_improvement,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
