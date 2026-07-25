"""v3_methodology：交叉拟合校准、阈值稳定性和配对统计推断。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .advanced_evaluation import classification_metrics, threshold_at_min_recall
from .config import SEED


class ProbabilityCalibrator:
    """一维概率校准器，支持 raw、sigmoid 和 isotonic。"""

    def __init__(self, method: str):
        self.method = method
        self.model = None

    def fit(self, probability, y):
        probability = np.asarray(probability, dtype=float)
        y = np.asarray(y, dtype=int)
        if self.method == "raw":
            return self
        if self.method == "sigmoid":
            self.model = LogisticRegression(C=1e6, max_iter=2000)
            self.model.fit(self._logit(probability).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(
                out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6
            )
            self.model.fit(probability, y)
        else:
            raise ValueError(self.method)
        return self

    def predict(self, probability):
        probability = np.asarray(probability, dtype=float)
        if self.method == "raw":
            return probability
        if self.method == "sigmoid":
            return self.model.predict_proba(
                self._logit(probability).reshape(-1, 1)
            )[:, 1]
        return self.model.predict(probability)

    @staticmethod
    def _logit(probability):
        clipped = np.clip(probability, 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped))


def calibration_intercept_slope(y, probability):
    """以 logit(p) 为自变量拟合校准截距和斜率。"""
    x = ProbabilityCalibrator._logit(np.asarray(probability)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=2000)
    model.fit(x, np.asarray(y, dtype=int))
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def probability_metrics(y, probability):
    intercept, slope = calibration_intercept_slope(y, probability)
    probability = np.clip(np.asarray(probability), 1e-6, 1 - 1e-6)
    return {
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability),
        "brier_score": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def select_calibration_method(
    metrics,
    isotonic_min_brier_gain=0.0,
    isotonic_logloss_tolerance=0.0,
):
    """Select raw/sigmoid first; require a material gain before using isotonic."""
    table = metrics.set_index("method")
    regular = table.loc[[name for name in ("raw", "sigmoid") if name in table.index]]
    baseline = str(
        regular.sort_values(["brier_score", "log_loss"]).index[0]
    )
    if "isotonic" not in table.index:
        return baseline
    brier_gain = float(
        table.loc[baseline, "brier_score"] - table.loc["isotonic", "brier_score"]
    )
    isotonic_logloss = float(table.loc["isotonic", "log_loss"])
    baseline_logloss = float(table.loc[baseline, "log_loss"])
    if (
        brier_gain >= isotonic_min_brier_gain
        and isotonic_logloss <= baseline_logloss + isotonic_logloss_tolerance
    ):
        return "isotonic"
    return baseline


def cross_fitted_calibration(
    y,
    raw_probability,
    n_splits=5,
    seed=SEED,
    isotonic_min_brier_gain=None,
    isotonic_logloss_tolerance=0.0,
):
    """在 OOF 概率上再次交叉拟合校准器，避免同样本拟合和评价校准。"""
    y = np.asarray(y, dtype=int)
    raw_probability = np.asarray(raw_probability, dtype=float)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    calibrated = {
        method: np.zeros(len(y), dtype=float)
        for method in ("raw", "sigmoid", "isotonic")
    }
    calibrated["raw"] = raw_probability.copy()
    for train_index, valid_index in splitter.split(raw_probability, y):
        for method in ("sigmoid", "isotonic"):
            calibrator = ProbabilityCalibrator(method).fit(
                raw_probability[train_index], y[train_index]
            )
            calibrated[method][valid_index] = calibrator.predict(
                raw_probability[valid_index]
            )

    rows = []
    for method, probability in calibrated.items():
        rows.append({"method": method, **probability_metrics(y, probability)})
    metrics = pd.DataFrame(rows).sort_values(
        ["brier_score", "log_loss", "method"], ascending=[True, True, True]
    )
    if isotonic_min_brier_gain is None:
        best_method = str(metrics.iloc[0]["method"])
    else:
        best_method = select_calibration_method(
            metrics,
            isotonic_min_brier_gain=isotonic_min_brier_gain,
            isotonic_logloss_tolerance=isotonic_logloss_tolerance,
        )
    final_calibrator = ProbabilityCalibrator(best_method).fit(raw_probability, y)
    return calibrated, metrics, best_method, final_calibrator


def fold_threshold_table(y, probability, folds, target_recall=0.90):
    rows = []
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    folds = np.asarray(folds, dtype=int)
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        threshold = threshold_at_min_recall(
            y[mask], probability[mask], target_recall
        )
        row = classification_metrics(
            "oof",
            "model",
            f"fold_{fold}",
            f"recall_{target_recall:.2f}",
            threshold,
            y[mask],
            probability[mask],
        )
        rows.append(
            {
                "fold": int(fold),
                "threshold_recall90": threshold,
                "achieved_recall": row["recall_sensitivity"],
                "precision": row["precision"],
                "specificity": row["specificity"],
                "n": row["n"],
                "positive_n": int(y[mask].sum()),
            }
        )
    return pd.DataFrame(rows)


def stratified_threshold_bootstrap(
    y,
    probability,
    target_recall=0.90,
    n_bootstrap=1000,
    seed=SEED,
):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    rows = []
    for iteration in range(n_bootstrap):
        index = np.concatenate(
            [
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True),
            ]
        )
        threshold = threshold_at_min_recall(
            y[index], probability[index], target_recall
        )
        predicted = probability[index] >= threshold
        rows.append(
            {
                "bootstrap": iteration + 1,
                "threshold": threshold,
                "recall": recall_score(y[index], predicted),
                "precision": precision_score(y[index], predicted, zero_division=0),
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "target_recall": target_recall,
        "bootstrap_replicates": n_bootstrap,
        "threshold_point": threshold_at_min_recall(y, probability, target_recall),
        "threshold_mean": float(frame["threshold"].mean()),
        "threshold_std": float(frame["threshold"].std(ddof=1)),
        "threshold_ci_lower_95": float(frame["threshold"].quantile(0.025)),
        "threshold_ci_upper_95": float(frame["threshold"].quantile(0.975)),
    }
    return frame, summary


def stratified_classification_bootstrap_ci(
    y,
    probability,
    threshold,
    n_bootstrap=1000,
    seed=SEED,
):
    """Fast fixed-threshold CI for classification metrics only.

    Within each outcome stratum, bootstrap resampling of a binary prediction is
    exactly represented by binomial draws from the observed TP and TN rates.
    This avoids recalculating ranking metrics when subgroup analysis only needs
    sensitivity, specificity, precision and F1.
    """
    y = np.asarray(y, dtype=int)
    predicted = np.asarray(probability, dtype=float) >= threshold
    positive_prediction = predicted[y == 1]
    negative_prediction = predicted[y == 0]
    n_positive = len(positive_prediction)
    n_negative = len(negative_prediction)
    if not n_positive or not n_negative:
        return pd.DataFrame()

    point_tp = int(positive_prediction.sum())
    point_tn = int((~negative_prediction).sum())
    rng = np.random.default_rng(seed)
    tp = rng.binomial(
        n_positive,
        point_tp / n_positive,
        size=n_bootstrap,
    )
    tn = rng.binomial(
        n_negative,
        point_tn / n_negative,
        size=n_bootstrap,
    )
    fn = n_positive - tp
    fp = n_negative - tn
    recall = tp / n_positive
    specificity = tn / n_negative
    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros(n_bootstrap, dtype=float),
        where=(tp + fp) > 0,
    )
    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros(n_bootstrap, dtype=float),
        where=(2 * tp + fp + fn) > 0,
    )
    point = {
        "recall_sensitivity": point_tp / n_positive,
        "specificity": point_tn / n_negative,
        "precision": (
            point_tp / (point_tp + n_negative - point_tn)
            if point_tp + n_negative - point_tn
            else 0.0
        ),
        "f1": (
            2 * point_tp
            / (2 * point_tp + n_negative - point_tn + n_positive - point_tp)
            if 2 * point_tp + n_negative - point_tn + n_positive - point_tp
            else 0.0
        ),
    }
    distributions = {
        "recall_sensitivity": recall,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
    }
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": point[metric],
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "bootstrap_method": "outcome_stratified_binomial_equivalent",
                "bootstrap_replicates": n_bootstrap,
            }
            for metric, values in distributions.items()
        ]
    )


def paired_bootstrap(
    y,
    probability_a,
    probability_b,
    threshold_a,
    threshold_b,
    name_a="XGBoost",
    name_b="PyTorchMLP",
    n_bootstrap=2000,
    seed=SEED,
):
    """相同病例索引同步抽样，计算 A-B 的指标差。"""
    y = np.asarray(y, dtype=int)
    probability_a = np.asarray(probability_a, dtype=float)
    probability_b = np.asarray(probability_b, dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for iteration in range(n_bootstrap):
        index = rng.choice(np.arange(len(y)), len(y), replace=True)
        sampled_y = y[index]
        if len(np.unique(sampled_y)) < 2:
            continue
        pa, pb = probability_a[index], probability_b[index]
        pred_a, pred_b = pa >= threshold_a, pb >= threshold_b
        metrics = {
            "roc_auc": roc_auc_score(sampled_y, pa)
            - roc_auc_score(sampled_y, pb),
            "average_precision": average_precision_score(sampled_y, pa)
            - average_precision_score(sampled_y, pb),
            "precision_at_recall90": precision_score(
                sampled_y, pred_a, zero_division=0
            )
            - precision_score(sampled_y, pred_b, zero_division=0),
            "specificity_at_recall90": _specificity(sampled_y, pred_a)
            - _specificity(sampled_y, pred_b),
        }
        rows.append({"bootstrap": iteration + 1, **metrics})
    distribution = pd.DataFrame(rows)

    point = {
        "roc_auc": roc_auc_score(y, probability_a) - roc_auc_score(y, probability_b),
        "average_precision": average_precision_score(y, probability_a)
        - average_precision_score(y, probability_b),
        "precision_at_recall90": precision_score(
            y, probability_a >= threshold_a, zero_division=0
        )
        - precision_score(y, probability_b >= threshold_b, zero_division=0),
        "specificity_at_recall90": _specificity(
            y, probability_a >= threshold_a
        )
        - _specificity(y, probability_b >= threshold_b),
    }
    summary = pd.DataFrame(
        [
            {
                "comparison": f"{name_a} - {name_b}",
                "metric": metric,
                "point_difference": value,
                "ci_lower_95": distribution[metric].quantile(0.025),
                "ci_upper_95": distribution[metric].quantile(0.975),
                "ci_contains_zero": bool(
                    distribution[metric].quantile(0.025)
                    <= 0
                    <= distribution[metric].quantile(0.975)
                ),
            }
            for metric, value in point.items()
        ]
    )
    return distribution, summary


def _specificity(y, predicted):
    y = np.asarray(y, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    negative = y == 0
    return float((predicted[negative] == 0).mean()) if negative.any() else np.nan


def save_calibration_bundle(
    output_dir: Path,
    model_name,
    metrics,
    best_method,
    calibrator,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / f"{model_name}_calibration_comparison.csv", index=False)
    joblib.dump(
        calibrator, output_dir / f"{model_name}_{best_method}_calibrator.joblib"
    )
    (output_dir / f"{model_name}_selection.json").write_text(
        json.dumps(
            {"selected_method": best_method}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
