"""按确认后的医学目标运行版本化 final_v2 实验，不覆盖 baseline。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from experiment.advanced_evaluation import (
    classification_metrics,
    evaluate_thresholds,
    plot_calibration,
    stratified_bootstrap_ci,
    threshold_at_min_recall,
)
from experiment.config import (
    DIABETES_TARGET,
    ILPD_FEATURES,
    ILPD_TARGET,
    SEED,
)
from experiment.evaluation import plot_confusions, plot_curves
from experiment.explanation import xgb_explanations
from experiment.io_utils import dataset_summary, save_json
from experiment.preprocessing import ILPDPreprocessor, ilpd_binary_target
from experiment.torch_mlp import refit_torch_mlp_full, train_torch_mlp


def parse_args():
    parser = argparse.ArgumentParser(description="Run confirmed final_v2 experiments.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data") / "datasets"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "v2_final" / "results",
    )
    parser.add_argument(
        "--ilpd-repeats", type=int, default=5, help="Repeated 5-fold CV repeats."
    )
    parser.add_argument(
        "--bootstrap", type=int, default=1000, help="ILPD bootstrap replicates."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke-test settings; not for formal reporting.",
    )
    return parser.parse_args()


def diabetes_target(values, definition):
    if definition == "confirmed":
        return (values == 2).astype(int)
    if definition == "dysglycemia":
        return (values > 0).astype(int)
    raise ValueError(definition)


def diabetes_models(positive_weight, quick=False):
    trees = 80 if quick else 300
    return {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        C=1.0,
                        max_iter=1000,
                        random_state=SEED,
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
                        n_estimators=trees,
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
        "XGBoost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=trees,
                        max_depth=4,
                        min_child_weight=5,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=5.0,
                        scale_pos_weight=positive_weight,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def unseen_profile_mask(train_features, test_features):
    train_hashes = set(
        pd.util.hash_pandas_object(train_features, index=False).to_numpy()
    )
    test_hashes = pd.util.hash_pandas_object(test_features, index=False).to_numpy()
    return ~np.fromiter((value in train_hashes for value in test_hashes), dtype=bool)


def local_shap_cases(pipeline, X_test, y_test, probability, output_dir):
    predicted = (probability >= 0.5).astype(int)
    cases = {}
    for name, mask in {
        "true_positive": (np.asarray(y_test) == 1) & (predicted == 1),
        "false_negative": (np.asarray(y_test) == 1) & (predicted == 0),
    }.items():
        indices = np.flatnonzero(mask)
        if len(indices):
            if name == "true_positive":
                cases[name] = int(indices[np.argmax(probability[indices])])
            else:
                cases[name] = int(indices[np.argmin(probability[indices])])

    transformed = np.asarray(pipeline[:-1].transform(X_test))
    model = pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(model)
    values = explainer(transformed)
    values.feature_names = list(X_test.columns)
    for name, index in cases.items():
        shap.plots.waterfall(values[index], max_display=12, show=False)
        plt.title(f"{name.replace('_', ' ').title()} | p={probability[index]:.3f}")
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_waterfall_{name}.png", dpi=180)
        plt.close()
    save_json(cases, output_dir / "shap_local_case_indices.json")


def run_diabetes_definition(
    train,
    test,
    output_dir,
    definition,
    include_deep_model,
    quick,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    y_all = diabetes_target(train[DIABETES_TARGET], definition)
    y_test = diabetes_target(test[DIABETES_TARGET], definition)
    X_all = train.drop(columns=[DIABETES_TARGET])
    X_test = test.drop(columns=[DIABETES_TARGET])
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED
    )
    save_json(
        dataset_summary(train, test, DIABETES_TARGET, y_all, y_test),
        output_dir / "eda_summary.json",
    )
    unseen = unseen_profile_mask(X_all, X_test)

    positive_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    fitted, validation_probabilities, fit_seconds = {}, {}, {}
    for name, model in diabetes_models(positive_weight, quick).items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds[name] = time.perf_counter() - start
        validation_probabilities[name] = model.predict_proba(X_valid)[:, 1]

        # 参数和阈值确定后，使用完整官方训练集重新拟合最终模型。
        final_weight = float((y_all == 0).sum() / (y_all == 1).sum())
        final_model = diabetes_models(final_weight, quick)[name]
        final_model.fit(X_all, y_all)
        fitted[name] = final_model
        joblib.dump(final_model, model_dir / f"{name}.joblib", compress=3)

    if include_deep_model:
        deep_dir = output_dir / "pytorch_mlp"
        predictor, _, metadata = train_torch_mlp(
            X_train,
            y_train,
            X_valid,
            y_valid,
            deep_dir,
            max_epochs=30 if quick else 150,
            patience=5 if quick else 15,
        )
        validation_probabilities["PyTorchDeepMLP"] = predictor.predict_proba(X_valid)[
            :, 1
        ]
        fitted["PyTorchDeepMLP"] = refit_torch_mlp_full(
            X_all,
            y_all,
            epochs=metadata["best_epoch"],
            output_dir=deep_dir,
        )
        fit_seconds["PyTorchDeepMLP"] = np.nan
        save_json(metadata, output_dir / "pytorch_mlp_metadata.json")

    thresholds, test_probabilities, rows = {}, {}, []
    for name, model in fitted.items():
        valid_probability = validation_probabilities[name]
        selected = {
            "validation_recall_0.90": threshold_at_min_recall(
                y_valid, valid_probability, 0.90
            ),
            "validation_recall_0.85": threshold_at_min_recall(
                y_valid, valid_probability, 0.85
            ),
        }
        thresholds[name] = {
            **selected,
            "validation_recall_at_selected_0.90": recall_score(
                y_valid,
                valid_probability >= selected["validation_recall_0.90"],
            ),
            "validation_ap": average_precision_score(y_valid, valid_probability),
            "validation_roc_auc": roc_auc_score(y_valid, valid_probability),
        }
        test_probability = model.predict_proba(X_test)[:, 1]
        test_probabilities[name] = test_probability
        rows.extend(
            evaluate_thresholds(
                f"diabetes_{definition}",
                name,
                y_test,
                test_probability,
                selected,
            )
        )
        rows.extend(
            evaluate_thresholds(
                f"diabetes_{definition}",
                name,
                y_test[unseen],
                test_probability[unseen],
                selected,
                scope="unseen_feature_profile",
            )
        )

    pd.DataFrame(rows).to_csv(output_dir / "metrics_all_thresholds.csv", index=False)
    pd.DataFrame({"y_true": y_test, **test_probabilities}).to_csv(
        output_dir / "test_predictions.csv", index=False
    )
    save_json(thresholds, output_dir / "validation_thresholds.json")
    plot_curves(
        f"Diabetes {definition}", y_test.to_numpy(), test_probabilities, output_dir
    )
    plot_confusions(
        f"Diabetes {definition}", y_test.to_numpy(), test_probabilities, output_dir
    )
    plot_calibration(
        f"Diabetes {definition}",
        y_test.to_numpy(),
        test_probabilities,
        output_dir / "calibration_curve.png",
    )

    if definition == "confirmed":
        xgb = fitted["XGBoost"]
        xgb_explanations(
            xgb,
            X_test,
            list(X_test.columns),
            output_dir,
            sample_size=500 if quick else 2000,
        )
        local_shap_cases(
            xgb,
            X_test,
            y_test.to_numpy(),
            test_probabilities["XGBoost"],
            output_dir,
        )
    return pd.DataFrame(rows)


def ilpd_models(quick=False):
    trees = 80 if quick else 300

    def pipe(model):
        return Pipeline(
            [
                ("preprocessor", ILPDPreprocessor()),
                ("scaler", StandardScaler()),
                ("model", model),
            ]
        )

    transform_grid = {
        "preprocessor__log_columns": [
            ("Alkphos", "Sgpt", "Sgot"),
            ("TB", "DB", "Alkphos", "Sgpt", "Sgot"),
        ]
    }
    return {
        "LogisticRegression": (
            pipe(
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=SEED
                )
            ),
            transform_grid | {"model__C": [0.01, 0.1, 1.0, 10.0]},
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
            transform_grid | {
                "model__C": [0.1, 0.5, 1.0, 5.0],
                "model__gamma": [0.01, 0.05, "scale"],
            },
        ),
        "RandomForest": (
            pipe(
                RandomForestClassifier(
                    n_estimators=trees,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            transform_grid | {
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [5, 10, 20],
            },
        ),
        "XGBoost": (
            pipe(
                XGBClassifier(
                    n_estimators=trees,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=SEED,
                )
            ),
            transform_grid | {
                "model__max_depth": [1, 2],
                "model__min_child_weight": [5, 15],
                "model__reg_lambda": [1.0, 5.0],
            },
        ),
    }


def repeated_oof_predictions(estimator, X, y, repeats):
    splitter = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=repeats, random_state=SEED
    )
    sums = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=int)
    fold_rows = []
    for fold, (train_index, valid_index) in enumerate(splitter.split(X, y), start=1):
        model = clone(estimator)
        model.fit(X.iloc[train_index], y.iloc[train_index])
        probability = model.predict_proba(X.iloc[valid_index])[:, 1]
        sums[valid_index] += probability
        counts[valid_index] += 1
        fold_rows.append(
            classification_metrics(
                "ilpd_cv",
                type(model.named_steps["model"]).__name__,
                "validation_fold",
                "default_0.5",
                0.5,
                y.iloc[valid_index],
                probability,
            )
            | {"fold": fold, "repeat": (fold - 1) // 5 + 1}
        )
    return sums / counts, pd.DataFrame(fold_rows)


def run_ilpd(data_dir, output_dir, repeats, bootstrap, quick):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    train = pd.read_csv(data_dir / "ilpd_train.csv")
    test = pd.read_csv(data_dir / "ilpd_test.csv")
    y_train = ilpd_binary_target(train[ILPD_TARGET])
    y_test = ilpd_binary_target(test[ILPD_TARGET])
    X_train = train.drop(columns=[ILPD_TARGET])
    X_test = test.drop(columns=[ILPD_TARGET])
    unseen = unseen_profile_mask(X_train, X_test)
    save_json(
        dataset_summary(train, test, ILPD_TARGET, y_train, y_test),
        output_dir / "eda_summary.json",
    )

    repeats = 2 if quick else repeats
    cv = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=repeats, random_state=SEED
    )
    rows, probabilities, thresholds, cv_summary = [], {}, {}, {}
    fold_frames = []
    for name, (pipeline, grid) in ilpd_models(quick).items():
        search = GridSearchCV(
            pipeline,
            grid,
            scoring={
                "roc_auc": "roc_auc",
                "average_precision": "average_precision",
            },
            refit="average_precision",
            cv=cv,
            # Windows 多进程会让每个 worker 重复加载 PyTorch/CUDA DLL，
            # 小样本 ILPD 上收益很小且容易耗尽页面文件，因此外层串行。
            n_jobs=1,
            return_train_score=True,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        joblib.dump(best, model_dir / f"{name}.joblib", compress=3)
        pd.DataFrame(search.cv_results_).to_csv(
            output_dir / f"cv_search_{name}.csv", index=False
        )

        oof_probability, fold_frame = repeated_oof_predictions(
            best, X_train, y_train, repeats
        )
        fold_frame["model_name"] = name
        fold_frames.append(fold_frame)
        selected = {
            "oof_recall_0.90": threshold_at_min_recall(
                y_train, oof_probability, 0.90
            ),
            "oof_recall_0.85": threshold_at_min_recall(
                y_train, oof_probability, 0.85
            ),
        }
        thresholds[name] = selected
        probability = best.predict_proba(X_test)[:, 1]
        probabilities[name] = probability
        rows.extend(
            evaluate_thresholds("ilpd", name, y_test, probability, selected)
        )
        rows.extend(
            evaluate_thresholds(
                "ilpd",
                name,
                y_test[unseen],
                probability[unseen],
                selected,
                scope="unseen_feature_profile",
            )
        )
        ci = stratified_bootstrap_ci(
            y_test,
            probability,
            selected["oof_recall_0.90"],
            n_bootstrap=100 if quick else bootstrap,
            seed=SEED,
        )
        ci.insert(0, "model", name)
        ci.to_csv(output_dir / f"bootstrap_ci_{name}.csv", index=False)
        cv_summary[name] = {
            "best_params": search.best_params_,
            "best_mean_cv_average_precision": float(search.best_score_),
            "mean_oof_roc_auc": float(roc_auc_score(y_train, oof_probability)),
            "mean_oof_average_precision": float(
                average_precision_score(y_train, oof_probability)
            ),
        }

    pd.concat(fold_frames, ignore_index=True).to_csv(
        output_dir / "repeated_cv_fold_metrics.csv", index=False
    )
    pd.DataFrame(rows).to_csv(output_dir / "metrics_all_thresholds.csv", index=False)
    pd.DataFrame({"y_true": y_test, **probabilities}).to_csv(
        output_dir / "test_predictions.csv", index=False
    )
    save_json(thresholds, output_dir / "oof_thresholds.json")
    save_json(cv_summary, output_dir / "cv_summary.json")
    plot_curves("ILPD final_v2", y_test.to_numpy(), probabilities, output_dir)
    plot_confusions("ILPD final_v2", y_test.to_numpy(), probabilities, output_dir)
    plot_calibration(
        "ILPD final_v2",
        y_test.to_numpy(),
        probabilities,
        output_dir / "calibration_curve.png",
    )
    xgb_model = joblib.load(model_dir / "XGBoost.joblib")
    xgb_explanations(
        xgb_model, X_test, ILPD_FEATURES, output_dir, sample_size=len(X_test)
    )
    local_shap_cases(
        xgb_model,
        X_test,
        y_test.to_numpy(),
        probabilities["XGBoost"],
        output_dir,
    )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": "final_v2",
        "random_state": SEED,
        "diabetes_primary_definition": "Diabetes_012 == 2",
        "diabetes_sensitivity_definition": "Diabetes_012 > 0",
        "primary_recall_constraint": 0.90,
        "comparison_recall_constraint": 0.85,
        "ilpd_repeated_cv_repeats": 2 if args.quick else args.ilpd_repeats,
        "bootstrap_replicates": 100 if args.quick else args.bootstrap,
        "quick": args.quick,
        "run_date": pd.Timestamp.now().isoformat(),
    }
    save_json(metadata, args.output_dir / "run_metadata.json")

    diabetes_train = pd.read_csv(args.data_dir / "diabetes_train.csv")
    diabetes_test = pd.read_csv(args.data_dir / "diabetes_test.csv")
    primary = run_diabetes_definition(
        diabetes_train,
        diabetes_test,
        args.output_dir / "diabetes_confirmed",
        "confirmed",
        include_deep_model=True,
        quick=args.quick,
    )
    sensitivity = run_diabetes_definition(
        diabetes_train,
        diabetes_test,
        args.output_dir / "diabetes_dysglycemia_sensitivity",
        "dysglycemia",
        include_deep_model=False,
        quick=args.quick,
    )
    ilpd = run_ilpd(
        args.data_dir,
        args.output_dir / "ilpd",
        args.ilpd_repeats,
        args.bootstrap,
        args.quick,
    )
    pd.concat([primary, sensitivity, ilpd], ignore_index=True).to_csv(
        args.output_dir / "all_metrics_all_thresholds.csv", index=False
    )
    print(f"final_v2 saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
