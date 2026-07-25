"""v3_methodology ILPD：嵌套重复 CV、OOF 校准与阈值稳定性。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    cross_validate,
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import make_scorer, recall_score
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .advanced_evaluation import (
    classification_metrics,
    plot_calibration,
    stratified_bootstrap_ci,
    threshold_at_min_recall,
)
from .config import ILPD_FEATURES, ILPD_TARGET, SEED
from .explanation import xgb_explanations
from .io_utils import save_json
from .v3_explanation import save_threshold_consistent_local_shap
from .preprocessing import ILPDPreprocessor, ilpd_binary_target
from .v3_statistics import (
    cross_fitted_calibration,
    save_calibration_bundle,
    stratified_threshold_bootstrap,
)


def _models_and_grids():
    def pipe(model):
        return Pipeline(
            [
                ("preprocessor", ILPDPreprocessor()),
                ("scaler", StandardScaler()),
                ("model", model),
            ]
        )

    return {
        "LogisticRegression": (
            pipe(
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=SEED
                )
            ),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "SVM_RBF": (
            pipe(
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=SEED,
                )
            ),
            {
                "model__C": [0.5, 1.0, 5.0],
                "model__gamma": [0.01, 0.05],
            },
        ),
        "RandomForest": (
            pipe(
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            {
                "model__max_depth": [2, 4],
                "model__min_samples_leaf": [10, 20],
            },
        ),
        "XGBoost": (
            pipe(
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            {
                "model__max_depth": [1, 2],
                "model__min_child_weight": [5, 15],
                "model__reg_lambda": [1.0],
            },
        ),
    }


def _nested_oof(X, y, model_name, estimator, grid, repeats, output_dir):
    outer = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=repeats, random_state=SEED
    )
    sums = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=int)
    long_rows, fold_rows = [], []
    for outer_fold, (train_index, valid_index) in enumerate(
        outer.split(X, y), start=1
    ):
        inner = StratifiedKFold(
            n_splits=3, shuffle=True, random_state=SEED + outer_fold
        )
        search = GridSearchCV(
            clone(estimator),
            grid,
            scoring="average_precision",
            refit=True,
            cv=inner,
            n_jobs=1,
        )
        search.fit(X.iloc[train_index], y.iloc[train_index])
        probability = search.best_estimator_.predict_proba(X.iloc[valid_index])[:, 1]
        sums[valid_index] += probability
        counts[valid_index] += 1
        threshold = threshold_at_min_recall(
            y.iloc[valid_index], probability, 0.90
        )
        fold_metric = classification_metrics(
            "ilpd_nested_cv",
            model_name,
            f"outer_fold_{outer_fold}",
            "fold_recall_0.90",
            threshold,
            y.iloc[valid_index],
            probability,
        )
        fold_rows.append(
            {
                "outer_fold": outer_fold,
                "repeat": (outer_fold - 1) // 5 + 1,
                "fold_within_repeat": (outer_fold - 1) % 5 + 1,
                "best_params": json.dumps(search.best_params_, ensure_ascii=False),
                "inner_best_ap": search.best_score_,
                **fold_metric,
            }
        )
        for index, value in zip(valid_index, probability):
            long_rows.append(
                {
                    "row_index": int(index),
                    "outer_fold": outer_fold,
                    "repeat": (outer_fold - 1) // 5 + 1,
                    "y_true": int(y.iloc[index]),
                    "raw_probability": value,
                }
            )
    pd.DataFrame(long_rows).to_csv(
        output_dir / f"{model_name}_outer_predictions_long.csv", index=False
    )
    pd.DataFrame(fold_rows).to_csv(
        output_dir / f"{model_name}_outer_fold_metrics.csv", index=False
    )
    return sums / counts, pd.DataFrame(fold_rows)


def _subgroup_metrics(X, y, probability, threshold, model_name):
    groups = {
        "Gender": X["Gender"].astype(str),
        "Age": pd.cut(
            X["Age"],
            bins=[0, 39, 59, np.inf],
            labels=["Age_under_40", "Age_40_59", "Age_60_plus"],
        ),
    }
    rows = []
    for variable, labels in groups.items():
        for level in labels.dropna().unique():
            mask = np.asarray(labels == level)
            if mask.sum() == 0 or len(np.unique(np.asarray(y)[mask])) < 2:
                continue
            row = classification_metrics(
                "ilpd",
                model_name,
                f"{variable}={level}",
                "nested_oof_recall_0.90",
                threshold,
                np.asarray(y)[mask],
                np.asarray(probability)[mask],
            )
            row["subgroup_variable"] = variable
            row["subgroup_level"] = str(level)
            row["positive_n"] = int(np.asarray(y)[mask].sum())
            row["descriptive_only"] = bool(mask.sum() < 50 or row["positive_n"] < 20)
            rows.append(row)
    return pd.DataFrame(rows)


def run_ilpd_nested(
    train_path: Path,
    test_path: Path,
    output_dir: Path,
    repeats=5,
    bootstrap_n=1000,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in (
        "nested_cv",
        "calibration",
        "threshold_stability",
        "subgroup_analysis",
        "models",
    ):
        (output_dir / subdir).mkdir(exist_ok=True)

    train = pd.read_csv(train_path)
    X = train.drop(columns=[ILPD_TARGET])
    y = ilpd_binary_target(train[ILPD_TARGET])
    oof_raw, fold_tables = {}, {}
    for name, (estimator, grid) in _models_and_grids().items():
        probability, fold_table = _nested_oof(
            X,
            y,
            name,
            estimator,
            grid,
            repeats,
            output_dir / "nested_cv",
        )
        oof_raw[name], fold_tables[name] = probability, fold_table

    oof_frame = pd.DataFrame({"y_true": y})
    selected_oof, calibrators, methods, thresholds = {}, {}, {}, {}
    selection_rows = []
    for name, probability in oof_raw.items():
        calibrated, comparison, method, calibrator = cross_fitted_calibration(
            y, probability
        )
        selected = calibrated[method]
        threshold = threshold_at_min_recall(y, selected, 0.90)
        selected_oof[name] = selected
        calibrators[name] = calibrator
        methods[name] = method
        thresholds[name] = threshold
        oof_frame[f"{name}_raw"] = probability
        oof_frame[f"{name}_{method}"] = selected
        save_calibration_bundle(
            output_dir / "calibration", name, comparison, method, calibrator
        )
        distribution, summary = stratified_threshold_bootstrap(
            y, selected, n_bootstrap=bootstrap_n
        )
        distribution.to_csv(
            output_dir / "threshold_stability" / f"{name}_threshold_bootstrap.csv",
            index=False,
        )
        save_json(
            summary,
            output_dir / "threshold_stability" / f"{name}_threshold_summary.json",
        )
        row = classification_metrics(
            "ilpd_nested_oof",
            name,
            "nested_oof",
            "recall_0.90",
            threshold,
            y,
            selected,
        )
        row["calibration_method"] = method
        row["outer_fold_ap_mean"] = fold_tables[name]["average_precision"].mean()
        row["outer_fold_ap_std"] = fold_tables[name]["average_precision"].std(ddof=1)
        selection_rows.append(row)
    oof_frame.to_csv(output_dir / "nested_cv" / "nested_oof_predictions.csv", index=False)
    selection = pd.DataFrame(selection_rows).sort_values(
        ["precision", "average_precision", "outer_fold_ap_std"],
        ascending=[False, False, True],
    )
    selection.to_csv(output_dir / "nested_oof_model_selection.csv", index=False)
    selected_main = str(selection.iloc[0]["model"])
    save_json(
        {
            "selected_main_model": selected_main,
            "selection_basis": "nested OOF recall>=0.90, precision, AP, fold stability",
            "fixed_test_not_used": True,
        },
        output_dir / "model_selection_decision_pretest.json",
    )

    final_models = {}
    final_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, (estimator, grid) in _models_and_grids().items():
        search = GridSearchCV(
            estimator,
            grid,
            scoring="average_precision",
            refit=True,
            cv=final_cv,
            n_jobs=1,
        )
        search.fit(X, y)
        final_models[name] = search.best_estimator_
        joblib.dump(
            search.best_estimator_, output_dir / "models" / f"{name}.joblib", compress=3
        )
        joblib.dump(
            calibrators[name],
            output_dir / "models" / f"{name}_calibrator.joblib",
            compress=3,
        )
        save_json(
            {
                "best_params": search.best_params_,
                "best_cv_average_precision": float(search.best_score_),
            },
            output_dir / "models" / f"{name}_final_search.json",
        )

    # 锁定全部开发决策后读取固定测试集。
    test = pd.read_csv(test_path)
    X_test = test.drop(columns=[ILPD_TARGET])
    y_test = ilpd_binary_target(test[ILPD_TARGET])
    test_frame = pd.DataFrame({"y_true": y_test})
    rows, probabilities = [], {}
    for name, model in final_models.items():
        raw = model.predict_proba(X_test)[:, 1]
        probability = calibrators[name].predict(raw)
        probabilities[name] = probability
        test_frame[f"{name}_raw"] = raw
        test_frame[f"{name}_calibrated"] = probability
        for strategy, threshold in (
            ("default_0.5", 0.5),
            ("nested_oof_recall_0.90", thresholds[name]),
        ):
            rows.append(
                classification_metrics(
                    "ilpd",
                    name,
                    "fixed_test",
                    strategy,
                    threshold,
                    y_test,
                    probability,
                )
            )
        ci = stratified_bootstrap_ci(
            y_test,
            probability,
            thresholds[name],
            n_bootstrap=bootstrap_n,
        )
        ci.insert(0, "model", name)
        ci.to_csv(output_dir / f"fixed_test_bootstrap_{name}.csv", index=False)
    test_frame.to_csv(output_dir / "fixed_test_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(output_dir / "fixed_test_metrics.csv", index=False)
    plot_calibration(
        "ILPD v3 calibrated",
        y_test,
        probabilities,
        output_dir / "calibration" / "fixed_test_reliability_curve.png",
    )
    _subgroup_metrics(
        X_test,
        y_test,
        probabilities[selected_main],
        thresholds[selected_main],
        selected_main,
    ).to_csv(
        output_dir / "subgroup_analysis" / "subgroup_metrics.csv", index=False
    )
    xgb_explanations(
        final_models["XGBoost"],
        X_test,
        ILPD_FEATURES,
        output_dir,
        sample_size=len(X_test),
    )
    save_threshold_consistent_local_shap(
        final_models["XGBoost"],
        X_test,
        y_test,
        test_frame["XGBoost_raw"].to_numpy(),
        probabilities["XGBoost"],
        thresholds["XGBoost"],
        output_dir / "local_shap",
        units={
            "Age": "years",
            "Gender": "Female/Male",
            "TB": "mg/dL",
            "DB": "mg/dL",
            "Alkphos": "U/L",
            "Sgpt": "IU/L",
            "Sgot": "IU/L",
            "TP": "g/dL",
            "ALB": "g/dL",
            "A/G Ratio": "ratio",
        },
    )
    return {
        "selected_main_model": selected_main,
        "oof_metrics": selection,
        "test_metrics": pd.DataFrame(rows),
    }


def run_preprocessing_ablation(
    train_path: Path,
    output_dir: Path,
    repeats=5,
):
    """LR 与 XGBoost 比较四种极端值处理，不使用固定测试集选方案。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_path)
    X = train.drop(columns=[ILPD_TARGET])
    y = ilpd_binary_target(train[ILPD_TARGET])
    log_columns = ("TB", "DB", "Alkphos", "Sgpt", "Sgot")
    variants = {
        "log1p_no_clipping": (
            ILPDPreprocessor(log_columns=log_columns, clip_quantile=None),
            StandardScaler(),
        ),
        "clip99_then_log1p": (
            ILPDPreprocessor(log_columns=log_columns, clip_quantile=0.99),
            StandardScaler(),
        ),
        "log1p_robust_scaler": (
            ILPDPreprocessor(log_columns=log_columns, clip_quantile=None),
            RobustScaler(),
        ),
        "raw_plus_extreme_flags": (
            ILPDPreprocessor(
                log_columns=(),
                clip_quantile=None,
                extreme_columns=log_columns,
                extreme_quantile=0.99,
            ),
            StandardScaler(),
        ),
    }
    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", C=0.1, max_iter=2000, random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=1,
            min_child_weight=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=SEED,
        ),
    }
    cv = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=repeats, random_state=SEED
    )

    def specificity(y_true, y_pred):
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        negative = y_true == 0
        return float((y_pred[negative] == 0).mean())

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "recall": make_scorer(recall_score),
        "specificity": make_scorer(specificity),
    }
    fold_frames, summary_rows = [], []
    for model_name, model in models.items():
        for variant_name, (preprocessor, scaler) in variants.items():
            pipeline = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("scaler", scaler),
                    ("model", clone(model)),
                ]
            )
            result = cross_validate(
                pipeline,
                X,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                return_train_score=False,
            )
            frame = pd.DataFrame(
                {
                    key.removeprefix("test_"): value
                    for key, value in result.items()
                    if key.startswith("test_")
                }
            )
            frame.insert(0, "fold", np.arange(1, len(frame) + 1))
            frame.insert(0, "preprocessing", variant_name)
            frame.insert(0, "model", model_name)
            fold_frames.append(frame)
            summary_rows.append(
                {
                    "model": model_name,
                    "preprocessing": variant_name,
                    **{
                        f"{metric}_mean": frame[metric].mean()
                        for metric in (
                            "average_precision",
                            "roc_auc",
                            "recall",
                            "specificity",
                        )
                    },
                    **{
                        f"{metric}_std": frame[metric].std(ddof=1)
                        for metric in (
                            "average_precision",
                            "roc_auc",
                            "recall",
                            "specificity",
                        )
                    },
                }
            )
    pd.concat(fold_frames, ignore_index=True).to_csv(
        output_dir / "ablation_fold_metrics.csv", index=False
    )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["model", "average_precision_mean"], ascending=[True, False]
    )
    summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    return summary
