"""糖尿病大样本分支：分层验证、类别加权、四模型比较。"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import DIABETES_TARGET, SEED
from .evaluation import metrics_row, plot_confusions, plot_curves
from .explanation import xgb_explanations
from .io_utils import dataset_summary, save_json
from .preprocessing import diabetes_binary_target


def build_models(positive_weight: float, quick: bool):
    """构建糖尿病模型；连续/等级特征对线性模型和 MLP 统一标准化。"""
    n_trees = 80 if quick else 250
    return {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=SEED
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=n_trees,
                        max_depth=14,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=n_trees,
                        max_depth=5,
                        learning_rate=0.08,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=positive_weight,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "MLP": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-4,
                        batch_size=512,
                        learning_rate_init=1e-3,
                        max_iter=20 if quick else 60,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=6,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def run(data_dir: Path, output_root: Path, quick=False):
    output_dir = output_root / "diabetes"
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "diabetes_train.csv")
    test = pd.read_csv(data_dir / "diabetes_test.csv")
    y_all = diabetes_binary_target(train[DIABETES_TARGET])
    y_test = diabetes_binary_target(test[DIABETES_TARGET])
    X_all = train.drop(columns=[DIABETES_TARGET])
    X_test = test.drop(columns=[DIABETES_TARGET])

    # 官方测试集始终隔离；仅从训练集分层划出 20% 作为验证集。
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED
    )
    save_json(
        dataset_summary(train, test, DIABETES_TARGET, y_all, y_test),
        output_dir / "eda_summary.json",
    )

    positive_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    models = build_models(positive_weight, quick)
    validation_rows, fitted, fit_times = [], {}, {}

    for name, model in models.items():
        start = time.perf_counter()
        if name == "MLP":
            weights = compute_sample_weight(class_weight="balanced", y=y_train)
            model.fit(X_train, y_train, model__sample_weight=weights)
        else:
            model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        probability = model.predict_proba(X_valid)[:, 1]
        validation_rows.append(
            metrics_row("diabetes_validation", name, y_valid, probability, elapsed)
        )
        fitted[name], fit_times[name] = model, elapsed

    pd.DataFrame(validation_rows).to_csv(
        output_dir / "validation_metrics.csv", index=False
    )

    test_rows, probabilities = [], {}
    for name, model in fitted.items():
        probability = model.predict_proba(X_test)[:, 1]
        probabilities[name] = probability
        test_rows.append(
            metrics_row("diabetes", name, y_test, probability, fit_times[name])
        )
        joblib.dump(model, model_dir / f"{name}.joblib", compress=3)

    pd.DataFrame(test_rows).to_csv(output_dir / "test_metrics.csv", index=False)
    pd.DataFrame({"y_true": y_test, **probabilities}).to_csv(
        output_dir / "test_predictions.csv", index=False
    )
    plot_curves("Diabetes", y_test.to_numpy(), probabilities, output_dir)
    plot_confusions("Diabetes", y_test.to_numpy(), probabilities, output_dir)
    xgb_explanations(
        fitted["XGBoost"],
        X_test,
        list(X_test.columns),
        output_dir,
        sample_size=500 if quick else 2000,
    )
    return pd.DataFrame(test_rows)

