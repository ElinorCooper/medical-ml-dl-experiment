"""v3_methodology 糖尿病：OOF 阈值、校准、Early Stopping 和统计比较。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .advanced_evaluation import (
    classification_metrics,
    plot_calibration,
    threshold_at_min_recall,
)
from .config import DIABETES_TARGET, SEED
from .explanation import xgb_explanations
from .io_utils import save_json
from .v3_explanation import save_threshold_consistent_local_shap
from .torch_mlp import refit_torch_mlp_full, train_torch_mlp
from .v3_statistics import (
    cross_fitted_calibration,
    fold_threshold_table,
    paired_bootstrap,
    save_calibration_bundle,
    stratified_classification_bootstrap_ci,
    stratified_threshold_bootstrap,
)


def diabetes_target(values, definition):
    if definition == "confirmed":
        return (values == 2).astype(int)
    if definition == "dysglycemia":
        return (values > 0).astype(int)
    if definition == "clear_case_0_vs_2":
        return (values == 2).astype(int)
    raise ValueError(definition)


def select_diabetes_model_with_equivalence(
    decision,
    precision_tolerance=0.005,
    ap_tolerance=0.005,
    brier_tolerance=0.002,
    target_recall=0.90,
):
    """Apply the pre-specified clinical constraint, then prefer a simpler tie."""
    table = decision.copy()
    eligible = table[table["recall_sensitivity"] >= target_recall].copy()
    if eligible.empty:
        eligible = table.copy()
        constraint_met = False
    else:
        constraint_met = True

    best_precision = float(eligible["precision"].max())
    equivalent = eligible[
        eligible["precision"] >= best_precision - precision_tolerance
    ].copy()
    best_ap = float(equivalent["average_precision"].max())
    equivalent = equivalent[
        equivalent["average_precision"] >= best_ap - ap_tolerance
    ].copy()
    best_brier = float(equivalent["brier_score"].min())
    equivalent = equivalent[
        equivalent["brier_score"] <= best_brier + brier_tolerance
    ].copy()

    preference = {
        "XGBoost_unweighted": 0,
        "XGBoost_weighted": 1,
        "LogisticRegression_weighted": 2,
        "RandomForest_weighted": 3,
        "PyTorchDeepMLP_weighted": 4,
    }
    equivalent["simplicity_priority"] = equivalent["model"].map(
        preference
    ).fillna(99)
    equivalent = equivalent.sort_values(
        [
            "simplicity_priority",
            "average_precision",
            "brier_score",
            "threshold_std",
        ],
        ascending=[True, False, True, True],
    )
    selected = str(equivalent.iloc[0]["model"])
    return selected, {
        "target_recall": target_recall,
        "recall_constraint_met": constraint_met,
        "precision_tolerance": precision_tolerance,
        "average_precision_tolerance": ap_tolerance,
        "brier_tolerance": brier_tolerance,
        "best_precision": best_precision,
        "equivalent_candidates": equivalent["model"].tolist(),
        "selected_model": selected,
    }


def _classical_models():
    return {
        "LogisticRegression_weighted": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        C=1.0,
                        max_iter=2000,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "RandomForest_weighted": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=10,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def _xgb_parameters(scale_pos_weight):
    return dict(
        n_estimators=2000,
        max_depth=4,
        min_child_weight=5,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=5.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric=["logloss", "auc", "aucpr"],
        early_stopping_rounds=60,
        n_jobs=-1,
        random_state=SEED,
    )


def _classical_oof(X, y, output_dir, n_splits=5):
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_assignment = np.zeros(len(y), dtype=int)
    raw = {
        name: np.zeros(len(y), dtype=float) for name in _classical_models()
    }
    for fold, (train_index, valid_index) in enumerate(splitter.split(X, y), start=1):
        fold_assignment[valid_index] = fold
        for name, template in _classical_models().items():
            model = clone(template)
            model.fit(X.iloc[train_index], y.iloc[train_index])
            raw[name][valid_index] = model.predict_proba(X.iloc[valid_index])[:, 1]
    return raw, fold_assignment


def _xgb_oof(X, y, output_dir, weighted, n_splits=5):
    name = "XGBoost_weighted" if weighted else "XGBoost_unweighted"
    curve_dir = output_dir / "xgboost_training_curves" / name
    curve_dir.mkdir(parents=True, exist_ok=True)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    probability = np.zeros(len(y), dtype=float)
    fold_assignment = np.zeros(len(y), dtype=int)
    best_iterations, curves = [], []
    for fold, (train_index, valid_index) in enumerate(splitter.split(X, y), start=1):
        fold_assignment[valid_index] = fold
        imputer = SimpleImputer(strategy="median")
        train_array = imputer.fit_transform(X.iloc[train_index])
        valid_array = imputer.transform(X.iloc[valid_index])
        fold_y = y.iloc[train_index]
        ratio = float((fold_y == 0).sum() / (fold_y == 1).sum()) if weighted else 1.0
        model = XGBClassifier(**_xgb_parameters(ratio))
        model.fit(
            train_array,
            fold_y,
            eval_set=[
                (train_array, fold_y),
                (valid_array, y.iloc[valid_index]),
            ],
            verbose=False,
        )
        probability[valid_index] = model.predict_proba(valid_array)[:, 1]
        best_iterations.append(int(model.best_iteration) + 1)
        result = model.evals_result()
        length = len(result["validation_0"]["logloss"])
        frame = pd.DataFrame(
            {
                "iteration": np.arange(1, length + 1),
                "train_logloss": result["validation_0"]["logloss"],
                "valid_logloss": result["validation_1"]["logloss"],
                "train_auc": result["validation_0"]["auc"],
                "valid_auc": result["validation_1"]["auc"],
                "train_aucpr": result["validation_0"]["aucpr"],
                "valid_aucpr": result["validation_1"]["aucpr"],
                "fold": fold,
            }
        )
        frame.to_csv(curve_dir / f"fold_{fold}_history.csv", index=False)
        curves.append(frame)
    pd.DataFrame(
        {"fold": range(1, n_splits + 1), "best_iteration": best_iterations}
    ).to_csv(curve_dir / "best_iterations.csv", index=False)
    _plot_xgb_curves(curves, curve_dir / "fold_training_curves.png")
    return name, probability, fold_assignment, best_iterations


def _plot_xgb_curves(curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for frame in curves:
        fold = int(frame["fold"].iloc[0])
        axes[0].plot(
            frame["iteration"], frame["valid_logloss"], alpha=0.75, label=f"Fold {fold}"
        )
        axes[1].plot(
            frame["iteration"], frame["valid_aucpr"], alpha=0.75, label=f"Fold {fold}"
        )
    axes[0].set(xlabel="Iteration", ylabel="Logloss", title="Validation Logloss")
    axes[1].set(xlabel="Iteration", ylabel="AUC-PR", title="Validation AUC-PR")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _pytorch_oof(X, y, output_dir, n_splits=5):
    model_name = "PyTorchDeepMLP_weighted"
    base_dir = output_dir / "pytorch_oof"
    base_dir.mkdir(parents=True, exist_ok=True)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    probability = np.zeros(len(y), dtype=float)
    fold_assignment = np.zeros(len(y), dtype=int)
    metadata_rows = []
    for fold, (train_index, valid_index) in enumerate(splitter.split(X, y), start=1):
        fold_assignment[valid_index] = fold
        predictor, _, metadata = train_torch_mlp(
            X.iloc[train_index],
            y.iloc[train_index],
            X.iloc[valid_index],
            y.iloc[valid_index],
            base_dir / f"fold_{fold}",
            max_epochs=120,
            patience=12,
            seed=SEED + fold,
            weighted=True,
        )
        probability[valid_index] = predictor.predict_proba(X.iloc[valid_index])[:, 1]
        metadata_rows.append({"fold": fold, **metadata})
    metadata_frame = pd.DataFrame(metadata_rows)
    metadata_frame.to_csv(base_dir / "fold_metadata.csv", index=False)
    return (
        model_name,
        probability,
        fold_assignment,
        metadata_frame["best_epoch"].astype(int).tolist(),
    )


def _fit_final_classical(X, y, xgb_iterations):
    models = {}
    for name, template in _classical_models().items():
        model = clone(template)
        model.fit(X, y)
        models[name] = model
    for weighted in (False, True):
        name = "XGBoost_weighted" if weighted else "XGBoost_unweighted"
        imputer = SimpleImputer(strategy="median")
        array = imputer.fit_transform(X)
        ratio = float((y == 0).sum() / (y == 1).sum()) if weighted else 1.0
        parameters = _xgb_parameters(ratio)
        parameters.pop("early_stopping_rounds")
        parameters["n_estimators"] = int(np.median(xgb_iterations[name]))
        model = XGBClassifier(**parameters)
        model.fit(array, y, verbose=False)
        models[name] = Pipeline([("imputer", imputer), ("model", model)])
    return models


def _screening_utility(model, threshold, y, probability):
    row = classification_metrics(
        "screening", model, "test", "oof_recall_0.90", threshold, y, probability
    )
    scale = 1000 / row["n"]
    tp, fn, fp, tn = (
        row["tp"] * scale,
        row["fn"] * scale,
        row["fp"] * scale,
        row["tn"] * scale,
    )
    return {
        "model": model,
        "threshold": threshold,
        "detected_patients_per_1000": tp,
        "missed_patients_per_1000": fn,
        "false_positives_per_1000": fp,
        "true_negatives_per_1000": tn,
        "number_needed_to_screen": 1000 / tp if tp else np.nan,
        "false_positives_per_detected_case": fp / tp if tp else np.nan,
    }


def _subgroups(X, y, probability, threshold, model_name):
    groups = {
        "Sex": X["Sex"].map({0.0: "Female", 1.0: "Male"}).fillna("Unknown"),
        "Age": pd.cut(
            X["Age"], bins=[0, 5, 9, 13], labels=["Age_1_5", "Age_6_9", "Age_10_13"]
        ),
        "BMI": pd.cut(
            X["BMI"], bins=[-np.inf, 24.9, 29.9, np.inf], labels=["BMI_normal", "BMI_overweight", "BMI_obese"]
        ),
        "HighBP": X["HighBP"].map({0.0: "No_HighBP", 1.0: "HighBP"}),
        "Income": pd.cut(
            X["Income"], bins=[0, 3, 6, 8], labels=["Income_low", "Income_mid", "Income_high"]
        ),
    }
    rows = []
    for variable, labels in groups.items():
        for level in labels.dropna().unique():
            mask = np.asarray(labels == level)
            if mask.sum() == 0 or len(np.unique(np.asarray(y)[mask])) < 2:
                continue
            row = classification_metrics(
                "diabetes_confirmed",
                model_name,
                f"{variable}={level}",
                "oof_recall_0.90",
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


def _subgroup_bootstrap_intervals(
    X,
    y,
    probability,
    threshold,
    model_name,
    n_bootstrap,
):
    groups = {
        "Sex": X["Sex"].map({0.0: "Female", 1.0: "Male"}).fillna("Unknown"),
        "Age": pd.cut(
            X["Age"],
            bins=[0, 5, 9, 13],
            labels=["Age_1_5", "Age_6_9", "Age_10_13"],
        ),
        "BMI": pd.cut(
            X["BMI"],
            bins=[-np.inf, 24.9, 29.9, np.inf],
            labels=["BMI_normal", "BMI_overweight", "BMI_obese"],
        ),
        "HighBP": X["HighBP"].map(
            {0.0: "No_HighBP", 1.0: "HighBP"}
        ),
        "Income": pd.cut(
            X["Income"],
            bins=[0, 3, 6, 8],
            labels=["Income_low", "Income_mid", "Income_high"],
        ),
    }
    rows = []
    y_array = np.asarray(y)
    probability_array = np.asarray(probability)
    for variable, labels in groups.items():
        for level in labels.dropna().unique():
            mask = np.asarray(labels == level)
            if mask.sum() == 0 or len(np.unique(y_array[mask])) < 2:
                continue
            intervals = stratified_classification_bootstrap_ci(
                y_array[mask],
                probability_array[mask],
                threshold,
                n_bootstrap=n_bootstrap,
            )
            intervals.insert(0, "n", int(mask.sum()))
            intervals.insert(0, "subgroup_level", str(level))
            intervals.insert(0, "subgroup_variable", variable)
            intervals.insert(0, "model", model_name)
            rows.append(intervals)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_primary_diabetes(
    train_path: Path,
    test_path: Path,
    output_dir: Path,
    threshold_bootstrap_n=1000,
    paired_bootstrap_n=2000,
    selection_policy="legacy",
    subgroup_bootstrap_n=0,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in (
        "oof_predictions",
        "calibration",
        "threshold_stability",
        "paired_bootstrap",
        "subgroup_analysis",
        "screening_utility",
        "models",
    ):
        (output_dir / subdir).mkdir(exist_ok=True)

    train = pd.read_csv(train_path)
    X = train.drop(columns=[DIABETES_TARGET])
    y = diabetes_target(train[DIABETES_TARGET], "confirmed")

    raw_oof, folds = _classical_oof(X, y, output_dir)
    xgb_iterations = {}
    for weighted in (False, True):
        name, probability, xgb_folds, iterations = _xgb_oof(
            X, y, output_dir, weighted
        )
        raw_oof[name] = probability
        xgb_iterations[name] = iterations
        assert np.array_equal(folds, xgb_folds)
    mlp_name, mlp_probability, mlp_folds, mlp_epochs = _pytorch_oof(
        X, y, output_dir
    )
    raw_oof[mlp_name] = mlp_probability
    assert np.array_equal(folds, mlp_folds)

    selected_oof, selections, calibrators, thresholds = {}, {}, {}, {}
    oof_frame = pd.DataFrame({"y_true": y, "fold": folds})
    decision_rows = []
    for name, probability in raw_oof.items():
        calibrated, comparison, method, calibrator = cross_fitted_calibration(
            y, probability
        )
        selected = calibrated[method]
        selected_oof[name] = selected
        calibrators[name] = calibrator
        threshold = threshold_at_min_recall(y, selected, 0.90)
        thresholds[name] = threshold
        save_calibration_bundle(
            output_dir / "calibration", name, comparison, method, calibrator
        )
        oof_frame[f"{name}_raw"] = probability
        oof_frame[f"{name}_{method}"] = selected
        fold_table = fold_threshold_table(y, selected, folds)
        fold_table.insert(1, "model", name)
        fold_table.to_csv(
            output_dir / "threshold_stability" / f"{name}_fold_thresholds.csv",
            index=False,
        )
        row_fold_ap = []
        for fold in sorted(np.unique(folds)):
            mask = folds == fold
            row_fold_ap.append(average_precision_score(y[mask], selected[mask]))
        distribution, summary = stratified_threshold_bootstrap(
            y,
            selected,
            n_bootstrap=threshold_bootstrap_n,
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
            "diabetes_confirmed_oof",
            name,
            "all_oof",
            "recall_0.90",
            threshold,
            y,
            selected,
        )
        row["calibration_method"] = method
        row["threshold_std"] = float(
            fold_table["threshold_recall90"].std(ddof=1)
        )
        row["fold_ap_mean"] = float(np.mean(row_fold_ap))
        row["fold_ap_std"] = float(np.std(row_fold_ap, ddof=1))
        decision_rows.append(row)
        selections[name] = {"calibration_method": method, "threshold": threshold}

    oof_frame.to_csv(
        output_dir / "oof_predictions" / "oof_predictions.csv", index=False
    )
    decision = pd.DataFrame(decision_rows).sort_values(
        ["precision", "average_precision", "brier_score"],
        ascending=[False, False, True],
    )
    decision.to_csv(output_dir / "oof_model_selection_metrics.csv", index=False)
    if selection_policy == "equivalence":
        selected_main, policy_details = select_diabetes_model_with_equivalence(
            decision
        )
    else:
        selected_main = str(decision.iloc[0]["model"])
        policy_details = {
            "selected_model": selected_main,
            "policy": "legacy_numeric_sort",
        }
    save_json(
        {
            "rule": (
                "OOF recall >= 0.90; apply equivalence tolerances to precision, "
                "AP and Brier; prefer the simpler probability model within ties"
                if selection_policy == "equivalence"
                else "OOF recall >= 0.90, then precision, AP and Brier"
            ),
            "selected_main_model_by_numeric_rule": selected_main,
            "selection_policy": selection_policy,
            "policy_details": policy_details,
            "test_not_used_for_selection": True,
            "model_selections": selections,
        },
        output_dir / "model_selection_decision_pretest.json",
    )

    final_models = _fit_final_classical(X, y, xgb_iterations)
    mlp_final = refit_torch_mlp_full(
        X,
        y,
        epochs=int(np.median(mlp_epochs)),
        output_dir=output_dir / "models",
        seed=SEED,
        weighted=True,
    )
    final_models[mlp_name] = mlp_final
    for name, model in final_models.items():
        if name != mlp_name:
            joblib.dump(model, output_dir / "models" / f"{name}.joblib", compress=3)
        joblib.dump(
            calibrators[name],
            output_dir / "models" / f"{name}_calibrator.joblib",
            compress=3,
        )

    # 所有方法、校准器和阈值均已锁定后，才读取固定测试集。
    test = pd.read_csv(test_path)
    X_test = test.drop(columns=[DIABETES_TARGET])
    y_test = diabetes_target(test[DIABETES_TARGET], "confirmed")
    test_frame = pd.DataFrame({"y_true": y_test})
    test_rows, utilities = [], []
    test_probability = {}
    for name, model in final_models.items():
        raw_probability = model.predict_proba(X_test)[:, 1]
        probability = calibrators[name].predict(raw_probability)
        test_probability[name] = probability
        test_frame[f"{name}_raw"] = raw_probability
        test_frame[f"{name}_calibrated"] = probability
        for strategy, threshold in (
            ("default_0.5", 0.5),
            ("oof_recall_0.90", thresholds[name]),
        ):
            test_rows.append(
                classification_metrics(
                    "diabetes_confirmed",
                    name,
                    "fixed_test",
                    strategy,
                    threshold,
                    y_test,
                    probability,
                )
            )
        utilities.append(
            _screening_utility(
                name, thresholds[name], y_test, probability
            )
        )
    test_frame.to_csv(output_dir / "fixed_test_predictions.csv", index=False)
    pd.DataFrame(test_rows).to_csv(
        output_dir / "fixed_test_metrics.csv", index=False
    )
    pd.DataFrame(utilities).to_csv(
        output_dir / "screening_utility" / "per_1000_screening.csv", index=False
    )
    plot_calibration(
        "Diabetes confirmed v3",
        y_test,
        test_probability,
        output_dir / "calibration" / "fixed_test_reliability_curve.png",
    )

    xgb_name = (
        selected_main
        if selected_main.startswith("XGBoost")
        else "XGBoost_unweighted"
    )
    distribution, summary = paired_bootstrap(
        y_test,
        test_probability[xgb_name],
        test_probability[mlp_name],
        thresholds[xgb_name],
        thresholds[mlp_name],
        name_a=xgb_name,
        name_b=mlp_name,
        n_bootstrap=paired_bootstrap_n,
    )
    distribution.to_csv(
        output_dir / "paired_bootstrap" / "xgb_vs_mlp_distribution.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "paired_bootstrap" / "xgb_vs_mlp_summary.csv", index=False
    )

    subgroup = _subgroups(
        X_test,
        y_test,
        test_probability[selected_main],
        thresholds[selected_main],
        selected_main,
    )
    subgroup.to_csv(
        output_dir / "subgroup_analysis" / "subgroup_metrics.csv", index=False
    )
    if subgroup_bootstrap_n:
        _subgroup_bootstrap_intervals(
            X_test,
            y_test,
            test_probability[selected_main],
            thresholds[selected_main],
            selected_main,
            subgroup_bootstrap_n,
        ).to_csv(
            output_dir
            / "subgroup_analysis"
            / "subgroup_bootstrap_95ci.csv",
            index=False,
        )

    xgb_model = final_models[xgb_name]
    xgb_explanations(
        xgb_model,
        X_test,
        list(X_test.columns),
        output_dir,
        sample_size=2000,
    )
    save_threshold_consistent_local_shap(
        xgb_model,
        X_test,
        y_test,
        test_frame[f"{xgb_name}_raw"].to_numpy(),
        test_probability[xgb_name],
        thresholds[xgb_name],
        output_dir / "local_shap",
        units={
            "BMI": "kg/m^2",
            "Age": "CDC age category 1-13",
            "GenHlth": "1=excellent ... 5=poor",
            "MentHlth": "unhealthy days in past 30 days",
            "PhysHlth": "unhealthy days in past 30 days",
            "Income": "income category 1-8",
            "Education": "education category 1-6",
        },
    )
    return {
        "selected_main_model": selected_main,
        "oof_metrics": decision,
        "test_metrics": pd.DataFrame(test_rows),
    }


def run_xgb_label_sensitivity(
    train_path: Path,
    test_path: Path,
    output_dir: Path,
    definition: str,
):
    """对扩展标签只运行同一套 XGBoost OOF 方法，避免扩大模型搜索。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if definition == "clear_case_0_vs_2":
        train = train[train[DIABETES_TARGET] != 1].reset_index(drop=True)
        test = test[test[DIABETES_TARGET] != 1].reset_index(drop=True)
    X = train.drop(columns=[DIABETES_TARGET])
    y = diabetes_target(train[DIABETES_TARGET], definition)
    name, raw_oof, folds, iterations = _xgb_oof(
        X, y, output_dir, weighted=True
    )
    calibrated, comparison, method, calibrator = cross_fitted_calibration(y, raw_oof)
    selected = calibrated[method]
    threshold = threshold_at_min_recall(y, selected, 0.90)
    comparison.to_csv(output_dir / "calibration_comparison.csv", index=False)
    pd.DataFrame(
        {"y_true": y, "fold": folds, "raw_probability": raw_oof, "probability": selected}
    ).to_csv(output_dir / "oof_predictions.csv", index=False)
    fold_threshold_table(y, selected, folds).to_csv(
        output_dir / "fold_thresholds.csv", index=False
    )

    imputer = SimpleImputer(strategy="median")
    array = imputer.fit_transform(X)
    ratio = float((y == 0).sum() / (y == 1).sum())
    parameters = _xgb_parameters(ratio)
    parameters.pop("early_stopping_rounds")
    parameters["n_estimators"] = int(np.median(iterations))
    model = XGBClassifier(**parameters)
    model.fit(array, y, verbose=False)
    pipeline = Pipeline([("imputer", imputer), ("model", model)])
    X_test = test.drop(columns=[DIABETES_TARGET])
    y_test = diabetes_target(test[DIABETES_TARGET], definition)
    probability = calibrator.predict(pipeline.predict_proba(X_test)[:, 1])
    rows = [
        classification_metrics(
            f"diabetes_{definition}",
            name,
            "fixed_test",
            strategy,
            value,
            y_test,
            probability,
        )
        for strategy, value in (("default_0.5", 0.5), ("oof_recall_0.90", threshold))
    ]
    pd.DataFrame(rows).to_csv(output_dir / "fixed_test_metrics.csv", index=False)
    save_json(
        {
            "definition": definition,
            "calibration_method": method,
            "oof_threshold_recall90": threshold,
            "median_best_iteration": int(np.median(iterations)),
        },
        output_dir / "selection.json",
    )
    return pd.DataFrame(rows)


def run_pytorch_multiseed(
    train_path: Path,
    test_path: Path,
    output_dir: Path,
    seeds=(42, 123, 2026, 3407, 20260),
):
    """固定同一验证划分，评价网络初始化与批次随机性的稳定性。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_path)
    X = train.drop(columns=[DIABETES_TARGET])
    y = diabetes_target(train[DIABETES_TARGET], "confirmed")
    train_index, valid_index = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )

    # 种子列表、结构和规则在读取测试集前已固定；测试结果不参与训练选择。
    test = pd.read_csv(test_path)
    X_test = test.drop(columns=[DIABETES_TARGET])
    y_test = diabetes_target(test[DIABETES_TARGET], "confirmed")
    rows = []
    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / "seed_result.json"
        if result_path.exists():
            rows.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue
        predictor, history, metadata = train_torch_mlp(
            X.iloc[train_index],
            y.iloc[train_index],
            X.iloc[valid_index],
            y.iloc[valid_index],
            seed_dir,
            max_epochs=120,
            patience=12,
            seed=seed,
            weighted=True,
        )
        validation_p = predictor.predict_proba(X.iloc[valid_index])[:, 1]
        fitted = refit_torch_mlp_full(
            X,
            y,
            epochs=metadata["best_epoch"],
            output_dir=seed_dir,
            seed=seed,
            weighted=True,
        )
        threshold = threshold_at_min_recall(
            y.iloc[valid_index], validation_p, 0.90
        )
        test_p = fitted.predict_proba(X_test)[:, 1]
        row = {
            "seed": seed,
            "best_epoch_ap": metadata["best_epoch"],
            "best_epoch_loss": metadata["best_validation_loss_epoch"],
            "validation_ap": average_precision_score(
                y.iloc[valid_index], validation_p
            ),
            "validation_roc_auc": roc_auc_score(
                y.iloc[valid_index], validation_p
            ),
            "validation_brier": brier_score_loss(
                y.iloc[valid_index], validation_p
            ),
            "validation_log_loss": log_loss(
                y.iloc[valid_index],
                np.clip(validation_p, 1e-6, 1 - 1e-6),
            ),
            "threshold": threshold,
            "test_ap": average_precision_score(y_test, test_p),
            "test_roc_auc": roc_auc_score(y_test, test_p),
            "test_recall": recall_score(y_test, test_p >= threshold),
            "test_precision": precision_score(
                y_test, test_p >= threshold, zero_division=0
            ),
        }
        save_json(row, result_path)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "multiseed_metrics.csv", index=False)
    summary = {
        column: {
            "mean": float(frame[column].mean()),
            "std": float(frame[column].std(ddof=1)),
            "min": float(frame[column].min()),
            "max": float(frame[column].max()),
        }
        for column in frame.columns
        if column != "seed"
    }
    save_json(summary, output_dir / "multiseed_summary.json")
    return frame


def run_profile_group_cv(
    train_path: Path,
    output_dir: Path,
    n_splits=5,
):
    """完全相同特征画像不跨训练/验证折的 XGBoost 敏感性分析。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_path)
    X = train.drop(columns=[DIABETES_TARGET])
    y = diabetes_target(train[DIABETES_TARGET], "confirmed")
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=SEED
    )
    probability = np.zeros(len(y), dtype=float)
    fold_assignment = np.zeros(len(y), dtype=int)
    rows = []
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        fold_assignment[valid_index] = fold
        imputer = SimpleImputer(strategy="median")
        train_array = imputer.fit_transform(X.iloc[train_index])
        valid_array = imputer.transform(X.iloc[valid_index])
        fold_y = y.iloc[train_index]
        ratio = float((fold_y == 0).sum() / (fold_y == 1).sum())
        model = XGBClassifier(**_xgb_parameters(ratio))
        model.fit(
            train_array,
            fold_y,
            eval_set=[(valid_array, y.iloc[valid_index])],
            verbose=False,
        )
        fold_probability = model.predict_proba(valid_array)[:, 1]
        probability[valid_index] = fold_probability
        threshold = threshold_at_min_recall(
            y.iloc[valid_index], fold_probability, 0.90
        )
        rows.append(
            classification_metrics(
                "diabetes_confirmed",
                "XGBoost_weighted",
                f"profile_group_fold_{fold}",
                "fold_recall_0.90",
                threshold,
                y.iloc[valid_index],
                fold_probability,
            )
            | {
                "fold": fold,
                "best_iteration": int(model.best_iteration) + 1,
                "train_unique_profiles": int(
                    np.unique(groups[train_index]).size
                ),
                "valid_unique_profiles": int(
                    np.unique(groups[valid_index]).size
                ),
            }
        )
    threshold = threshold_at_min_recall(y, probability, 0.90)
    summary = classification_metrics(
        "diabetes_confirmed",
        "XGBoost_weighted",
        "profile_group_oof",
        "oof_recall_0.90",
        threshold,
        y,
        probability,
    )
    pd.DataFrame(rows).to_csv(output_dir / "group_fold_metrics.csv", index=False)
    pd.DataFrame(
        {
            "y_true": y,
            "profile_hash": groups.astype(str),
            "fold": fold_assignment,
            "raw_probability": probability,
        }
    ).to_csv(output_dir / "group_oof_predictions.csv", index=False)
    save_json(
        {
            **summary,
            "group_definition": "exactly identical complete feature profiles",
            "group_is_not_patient_id": True,
            "unique_profiles": int(np.unique(groups).size),
        },
        output_dir / "group_cv_summary.json",
    )
    return summary
