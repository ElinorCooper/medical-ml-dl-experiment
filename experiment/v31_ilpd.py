"""Strict v3.1 ILPD validation with train-only calibration and thresholds."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)

from .advanced_evaluation import (
    classification_metrics,
    plot_calibration,
    stratified_bootstrap_ci,
    threshold_at_min_recall,
)
from .config import ILPD_FEATURES, ILPD_TARGET, SEED
from .explanation import xgb_explanations
from .io_utils import save_json
from .preprocessing import ilpd_binary_target
from .v3_explanation import save_threshold_consistent_local_shap
from .v3_ilpd import _models_and_grids, _subgroup_metrics
from .v3_statistics import (
    cross_fitted_calibration,
    save_calibration_bundle,
    stratified_classification_bootstrap_ci,
    stratified_threshold_bootstrap,
)


TARGET_RECALL = 0.90
ISOTONIC_MIN_BRIER_GAIN = 0.002
ISOTONIC_LOGLOSS_TOLERANCE = 0.005


def _strict_nested_oof(
    X,
    y,
    model_name,
    estimator,
    grid,
    repeats,
    output_dir,
):
    """Select tuning, calibration and threshold without outer-fold labels."""
    outer = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=repeats,
        random_state=SEED,
    )
    raw_sums = np.zeros(len(y), dtype=float)
    calibrated_sums = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=int)
    long_rows = []
    fold_rows = []

    for outer_fold, (train_index, valid_index) in enumerate(
        outer.split(X, y),
        start=1,
    ):
        fold_seed = SEED + outer_fold
        inner_search = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=fold_seed,
        )
        search = GridSearchCV(
            clone(estimator),
            grid,
            scoring="average_precision",
            refit=True,
            cv=inner_search,
            n_jobs=1,
        )
        X_outer_train = X.iloc[train_index]
        y_outer_train = y.iloc[train_index]
        X_outer_valid = X.iloc[valid_index]
        y_outer_valid = y.iloc[valid_index]
        search.fit(X_outer_train, y_outer_train)

        inner_oof_splitter = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=fold_seed,
        )
        inner_raw_oof = cross_val_predict(
            clone(search.best_estimator_),
            X_outer_train,
            y_outer_train,
            cv=inner_oof_splitter,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        (
            inner_calibrated,
            calibration_comparison,
            calibration_method,
            calibrator,
        ) = cross_fitted_calibration(
            y_outer_train,
            inner_raw_oof,
            n_splits=3,
            seed=fold_seed + 10_000,
            isotonic_min_brier_gain=ISOTONIC_MIN_BRIER_GAIN,
            isotonic_logloss_tolerance=ISOTONIC_LOGLOSS_TOLERANCE,
        )
        inner_probability = inner_calibrated[calibration_method]
        threshold = threshold_at_min_recall(
            y_outer_train,
            inner_probability,
            TARGET_RECALL,
        )

        outer_raw = search.best_estimator_.predict_proba(X_outer_valid)[:, 1]
        outer_probability = calibrator.predict(outer_raw)
        raw_sums[valid_index] += outer_raw
        calibrated_sums[valid_index] += outer_probability
        counts[valid_index] += 1

        fold_metric = classification_metrics(
            "ilpd_strict_nested_cv",
            model_name,
            f"outer_fold_{outer_fold}",
            "inner_oof_threshold_recall_0.90",
            threshold,
            y_outer_valid,
            outer_probability,
        )
        fold_rows.append(
            {
                "outer_fold": outer_fold,
                "repeat": (outer_fold - 1) // 5 + 1,
                "fold_within_repeat": (outer_fold - 1) % 5 + 1,
                "best_params": json.dumps(
                    search.best_params_,
                    ensure_ascii=False,
                ),
                "inner_best_ap": float(search.best_score_),
                "inner_calibration_method": calibration_method,
                "inner_threshold": threshold,
                "threshold_selected_from": "outer_train_inner_oof",
                "outer_recall_target_met": bool(
                    fold_metric["recall_sensitivity"] >= TARGET_RECALL
                ),
                "isotonic_min_brier_gain": ISOTONIC_MIN_BRIER_GAIN,
                **fold_metric,
            }
        )

        calibration_lookup = calibration_comparison.set_index("method")
        for index, raw_value, probability_value in zip(
            valid_index,
            outer_raw,
            outer_probability,
        ):
            long_rows.append(
                {
                    "row_index": int(index),
                    "outer_fold": outer_fold,
                    "repeat": (outer_fold - 1) // 5 + 1,
                    "fold_within_repeat": (outer_fold - 1) % 5 + 1,
                    "model": model_name,
                    "y_true": int(y.iloc[index]),
                    "raw_probability": float(raw_value),
                    "calibrated_probability": float(probability_value),
                    "inner_calibration_method": calibration_method,
                    "inner_threshold": threshold,
                    "predicted_positive": bool(probability_value >= threshold),
                    "inner_selected_brier": float(
                        calibration_lookup.loc[
                            calibration_method,
                            "brier_score",
                        ]
                    ),
                }
            )

    if not np.all(counts == repeats):
        raise RuntimeError(
            f"{model_name}: each patient should have {repeats} outer predictions"
        )
    long_frame = pd.DataFrame(long_rows)
    fold_frame = pd.DataFrame(fold_rows)
    long_frame.to_csv(
        output_dir / f"{model_name}_outer_predictions_long.csv",
        index=False,
    )
    fold_frame.to_csv(
        output_dir / f"{model_name}_outer_fold_metrics.csv",
        index=False,
    )
    return (
        raw_sums / counts,
        calibrated_sums / counts,
        fold_frame,
        long_frame,
    )


def _fold_distribution_summary(fold_metrics):
    metrics = [
        "recall_sensitivity",
        "precision",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
        "threshold",
    ]
    rows = []
    for model_name, frame in fold_metrics.items():
        for metric in metrics:
            values = frame[metric].astype(float)
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "n_outer_folds": int(len(values)),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def _outer_selection_table(fold_metrics, patient_workpoints):
    rows = []
    for model_name, frame in fold_metrics.items():
        workpoint = patient_workpoints.loc[
            patient_workpoints["model"] == model_name
        ].iloc[0]
        rows.append(
            {
                "model": model_name,
                "outer_recall_mean": float(frame["recall_sensitivity"].mean()),
                "outer_recall_sd": float(frame["recall_sensitivity"].std(ddof=1)),
                "outer_precision_mean": float(frame["precision"].mean()),
                "outer_precision_sd": float(frame["precision"].std(ddof=1)),
                "outer_specificity_mean": float(frame["specificity"].mean()),
                "outer_specificity_sd": float(frame["specificity"].std(ddof=1)),
                "outer_ap_mean": float(frame["average_precision"].mean()),
                "outer_ap_sd": float(frame["average_precision"].std(ddof=1)),
                "outer_auc_mean": float(frame["roc_auc"].mean()),
                "outer_brier_mean": float(frame["brier_score"].mean()),
                "outer_threshold_mean": float(frame["threshold"].mean()),
                "outer_threshold_sd": float(frame["threshold"].std(ddof=1)),
                "outer_target_met_rate": float(
                    frame["outer_recall_target_met"].mean()
                ),
                "patient_average_oof_threshold": float(workpoint["threshold"]),
                "patient_average_oof_recall": float(
                    workpoint["recall_sensitivity"]
                ),
                "patient_average_oof_precision": float(workpoint["precision"]),
                "patient_average_oof_specificity": float(
                    workpoint["specificity"]
                ),
                "patient_average_oof_ap": float(workpoint["average_precision"]),
                "patient_average_oof_brier": float(workpoint["brier_score"]),
            }
        )
    table = pd.DataFrame(rows)
    table["outer_recall_constraint_met"] = (
        table["outer_recall_mean"] >= TARGET_RECALL
    )
    eligible = table[table["outer_recall_constraint_met"]].copy()
    fallback = eligible.empty
    if fallback:
        ranked = table.sort_values(
            [
                "outer_recall_mean",
                "outer_precision_mean",
                "outer_ap_mean",
                "outer_ap_sd",
            ],
            ascending=[False, False, False, True],
        )
    else:
        ranked = eligible.sort_values(
            [
                "outer_precision_mean",
                "outer_ap_mean",
                "outer_ap_sd",
                "outer_brier_mean",
            ],
            ascending=[False, False, True, True],
        )
    selected = str(ranked.iloc[0]["model"])
    table["selected_main_model"] = table["model"] == selected
    table = table.sort_values(
        ["selected_main_model", "outer_precision_mean", "outer_ap_mean"],
        ascending=[False, False, False],
    )
    decision = {
        "selected_main_model": selected,
        "selection_basis": (
            "Strict repeated outer-CV threshold transfer: require mean outer "
            "recall >= 0.90, then maximize outer precision, AP and fold "
            "stability. If no model meets the constraint, use highest recall."
        ),
        "fallback_to_highest_outer_recall": fallback,
        "target_recall": TARGET_RECALL,
        "fixed_test_not_used": True,
        "patient_average_oof_is_auxiliary": True,
    }
    return table, decision


def _ilpd_subgroup_bootstrap(
    X,
    y,
    probability,
    threshold,
    model_name,
    n_bootstrap,
):
    groups = {
        "Gender": X["Gender"].astype(str),
        "Age": pd.cut(
            X["Age"],
            bins=[0, 39, 59, np.inf],
            labels=["Age_under_40", "Age_40_59", "Age_60_plus"],
        ),
    }
    y_array = np.asarray(y)
    probability_array = np.asarray(probability)
    rows = []
    for variable, labels in groups.items():
        for level in labels.dropna().unique():
            mask = np.asarray(labels == level)
            if mask.sum() == 0 or len(np.unique(y_array[mask])) < 2:
                continue
            frame = stratified_classification_bootstrap_ci(
                y_array[mask],
                probability_array[mask],
                threshold,
                n_bootstrap=n_bootstrap,
            )
            frame.insert(0, "n", int(mask.sum()))
            frame.insert(0, "subgroup_level", str(level))
            frame.insert(0, "subgroup_variable", variable)
            frame.insert(0, "model", model_name)
            rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_ilpd_nested_strict(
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

    patient_raw = {}
    patient_calibrated = {}
    fold_metrics = {}
    all_long = []
    all_fold = []
    for name, (estimator, grid) in _models_and_grids().items():
        raw, calibrated, fold_frame, long_frame = _strict_nested_oof(
            X,
            y,
            name,
            estimator,
            grid,
            repeats,
            output_dir / "nested_cv",
        )
        patient_raw[name] = raw
        patient_calibrated[name] = calibrated
        fold_metrics[name] = fold_frame
        all_long.append(long_frame)
        all_fold.append(fold_frame.assign(model_name=name))

    pd.concat(all_long, ignore_index=True).to_csv(
        output_dir / "nested_cv" / "ilpd_outer_fold_predictions.csv",
        index=False,
    )
    pd.concat(all_fold, ignore_index=True).to_csv(
        output_dir / "nested_cv" / "ilpd_outer_fold_metrics.csv",
        index=False,
    )
    distribution = _fold_distribution_summary(fold_metrics)
    distribution.to_csv(
        output_dir / "nested_cv" / "ilpd_fold_distribution_summary.csv",
        index=False,
    )

    patient_frame = pd.DataFrame({"y_true": y})
    patient_workpoint_rows = []
    for name, probability in patient_calibrated.items():
        threshold = threshold_at_min_recall(y, probability, TARGET_RECALL)
        patient_frame[f"{name}_raw_average"] = patient_raw[name]
        patient_frame[f"{name}_calibrated_average"] = probability
        patient_workpoint_rows.append(
            classification_metrics(
                "ilpd_patient_average_nested_oof",
                name,
                "patient_average_oof_auxiliary",
                "threshold_selected_on_patient_average_oof",
                threshold,
                y,
                probability,
            )
        )
    patient_frame.to_csv(
        output_dir / "nested_cv" / "nested_oof_patient_average_predictions.csv",
        index=False,
    )
    patient_workpoints = pd.DataFrame(patient_workpoint_rows)
    patient_workpoints.to_csv(
        output_dir / "nested_cv" / "patient_average_oof_workpoints.csv",
        index=False,
    )

    selection, decision = _outer_selection_table(
        fold_metrics,
        patient_workpoints,
    )
    selection.to_csv(
        output_dir / "nested_oof_model_selection.csv",
        index=False,
    )
    save_json(
        decision,
        output_dir / "model_selection_decision_pretest.json",
    )
    selected_main = decision["selected_main_model"]

    final_models = {}
    final_calibrators = {}
    final_thresholds = {}
    final_methods = {}
    development_frame = pd.DataFrame({"y_true": y})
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
        deployment_oof_splitter = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=SEED,
        )
        raw_development_oof = cross_val_predict(
            clone(search.best_estimator_),
            X,
            y,
            cv=deployment_oof_splitter,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        (
            calibrated,
            comparison,
            method,
            calibrator,
        ) = cross_fitted_calibration(
            y,
            raw_development_oof,
            n_splits=5,
            seed=SEED + 20_000,
            isotonic_min_brier_gain=ISOTONIC_MIN_BRIER_GAIN,
            isotonic_logloss_tolerance=ISOTONIC_LOGLOSS_TOLERANCE,
        )
        selected_probability = calibrated[method]
        threshold = threshold_at_min_recall(
            y,
            selected_probability,
            TARGET_RECALL,
        )
        final_models[name] = search.best_estimator_
        final_calibrators[name] = calibrator
        final_thresholds[name] = threshold
        final_methods[name] = method
        development_frame[f"{name}_raw"] = raw_development_oof
        development_frame[f"{name}_{method}"] = selected_probability

        save_calibration_bundle(
            output_dir / "calibration",
            name,
            comparison,
            method,
            calibrator,
        )
        threshold_distribution, threshold_summary = stratified_threshold_bootstrap(
            y,
            selected_probability,
            target_recall=TARGET_RECALL,
            n_bootstrap=bootstrap_n,
        )
        threshold_distribution.to_csv(
            output_dir
            / "threshold_stability"
            / f"{name}_threshold_bootstrap.csv",
            index=False,
        )
        save_json(
            threshold_summary,
            output_dir
            / "threshold_stability"
            / f"{name}_threshold_summary.json",
        )
        joblib.dump(
            search.best_estimator_,
            output_dir / "models" / f"{name}.joblib",
            compress=3,
        )
        joblib.dump(
            calibrator,
            output_dir / "models" / f"{name}_calibrator.joblib",
            compress=3,
        )
        save_json(
            {
                "best_params": search.best_params_,
                "best_cv_average_precision": float(search.best_score_),
                "calibration_method": method,
                "threshold_recall_0.90": threshold,
                "threshold_source": "full_training_fixed_parameter_oof",
            },
            output_dir / "models" / f"{name}_final_search.json",
        )
    development_frame.to_csv(
        output_dir / "nested_cv" / "final_development_oof_predictions.csv",
        index=False,
    )

    test = pd.read_csv(test_path)
    X_test = test.drop(columns=[ILPD_TARGET])
    y_test = ilpd_binary_target(test[ILPD_TARGET])
    test_frame = pd.DataFrame({"y_true": y_test})
    test_rows = []
    test_probabilities = {}
    for name, model in final_models.items():
        raw = model.predict_proba(X_test)[:, 1]
        probability = final_calibrators[name].predict(raw)
        test_probabilities[name] = probability
        test_frame[f"{name}_raw"] = raw
        test_frame[f"{name}_calibrated"] = probability
        for strategy, threshold in (
            ("default_0.5", 0.5),
            (
                "full_training_oof_recall_0.90",
                final_thresholds[name],
            ),
        ):
            test_rows.append(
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
            final_thresholds[name],
            n_bootstrap=bootstrap_n,
        )
        ci.insert(0, "model", name)
        ci.to_csv(
            output_dir / f"fixed_test_bootstrap_{name}.csv",
            index=False,
        )

    test_frame.to_csv(
        output_dir / "fixed_test_predictions.csv",
        index=False,
    )
    test_metrics = pd.DataFrame(test_rows)
    test_metrics.to_csv(
        output_dir / "fixed_test_metrics.csv",
        index=False,
    )
    plot_calibration(
        "ILPD v3.1 calibrated",
        y_test,
        test_probabilities,
        output_dir / "calibration" / "fixed_test_reliability_curve.png",
    )

    subgroup = _subgroup_metrics(
        X_test,
        y_test,
        test_probabilities[selected_main],
        final_thresholds[selected_main],
        selected_main,
    )
    subgroup.to_csv(
        output_dir / "subgroup_analysis" / "subgroup_metrics.csv",
        index=False,
    )
    _ilpd_subgroup_bootstrap(
        X_test,
        y_test,
        test_probabilities[selected_main],
        final_thresholds[selected_main],
        selected_main,
        bootstrap_n,
    ).to_csv(
        output_dir / "subgroup_analysis" / "subgroup_bootstrap_95ci.csv",
        index=False,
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
        test_probabilities["XGBoost"],
        final_thresholds["XGBoost"],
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
    save_json(
        {
            "selected_main_model": selected_main,
            "final_calibration_methods": final_methods,
            "final_thresholds": final_thresholds,
            "fixed_test_not_used_for_selection": True,
        },
        output_dir / "locked_deployment_settings.json",
    )
    return {
        "selected_main_model": selected_main,
        "outer_selection_metrics": selection,
        "test_metrics": test_metrics,
    }
