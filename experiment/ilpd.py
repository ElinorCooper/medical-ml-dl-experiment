"""ILPD 小样本分支：折内预处理、分层 5 折调参、四模型比较。"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import ILPD_FEATURES, ILPD_TARGET, SEED
from .evaluation import metrics_row, plot_confusions, plot_curves
from .explanation import xgb_explanations
from .io_utils import dataset_summary, save_json
from .preprocessing import ILPDPreprocessor, ilpd_binary_target


def build_models(quick=False):
    """返回模型 Pipeline 和各自的小规模参数网格。"""
    n_trees = 60 if quick else 200

    def pipeline(model):
        return Pipeline(
            [
                ("preprocessor", ILPDPreprocessor()),
                ("scaler", StandardScaler()),
                ("model", model),
            ]
        )

    return {
        "LogisticRegression": (
            pipeline(
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=SEED
                )
            ),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "SVM_RBF": (
            pipeline(
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=SEED,
                )
            ),
            {"model__C": [0.5, 1.0, 5.0], "model__gamma": ["scale", 0.05]},
        ),
        "RandomForest": (
            pipeline(
                RandomForestClassifier(
                    n_estimators=n_trees,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            {"model__max_depth": [3, 5], "model__min_samples_leaf": [3, 8]},
        ),
        "XGBoost": (
            pipeline(
                XGBClassifier(
                    n_estimators=n_trees,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            {"model__max_depth": [2, 3], "model__min_child_weight": [3, 8]},
        ),
    }


def run(data_dir: Path, output_root: Path, quick=False):
    output_dir = output_root / "ilpd"
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "ilpd_train.csv")
    test = pd.read_csv(data_dir / "ilpd_test.csv")
    y_train = ilpd_binary_target(train[ILPD_TARGET])
    y_test = ilpd_binary_target(test[ILPD_TARGET])
    X_train = train.drop(columns=[ILPD_TARGET])
    X_test = test.drop(columns=[ILPD_TARGET])
    save_json(
        dataset_summary(train, test, ILPD_TARGET, y_train, y_test),
        output_dir / "eda_summary.json",
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, probabilities, best_params = [], {}, {}

    for name, (pipeline, grid) in build_models(quick).items():
        search = GridSearchCV(
            pipeline,
            grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        start = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        probability = search.best_estimator_.predict_proba(X_test)[:, 1]
        probabilities[name] = probability
        rows.append(metrics_row("ilpd", name, y_test, probability, elapsed))
        best_params[name] = {
            "best_params": search.best_params_,
            "best_mean_cv_roc_auc": float(search.best_score_),
            "best_std_cv_roc_auc": float(
                search.cv_results_["std_test_score"][search.best_index_]
            ),
        }
        pd.DataFrame(search.cv_results_).to_csv(
            output_dir / f"cv_results_{name}.csv", index=False
        )
        joblib.dump(search.best_estimator_, model_dir / f"{name}.joblib", compress=3)
        if name == "XGBoost":
            best_xgb = search.best_estimator_

    pd.DataFrame(rows).to_csv(output_dir / "test_metrics.csv", index=False)
    pd.DataFrame({"y_true": y_test, **probabilities}).to_csv(
        output_dir / "test_predictions.csv", index=False
    )
    save_json(best_params, output_dir / "best_cv_params.json")
    plot_curves("ILPD", y_test.to_numpy(), probabilities, output_dir)
    plot_confusions("ILPD", y_test.to_numpy(), probabilities, output_dir)
    xgb_explanations(
        best_xgb,
        X_test,
        ILPD_FEATURES,
        output_dir,
        sample_size=len(X_test),
    )
    return pd.DataFrame(rows)

