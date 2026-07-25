"""final_v2 使用的医学阈值、扩展指标、校准和置信区间工具。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_at_min_recall(y_true, y_prob, min_recall: float) -> float:
    """选择满足最低召回率的最高阈值，以尽量减少误报。

    阈值只能由训练集内部验证预测或 OOF 预测计算。
    """
    order = np.argsort(-np.asarray(y_prob))
    y_sorted = np.asarray(y_true)[order]
    p_sorted = np.asarray(y_prob)[order]
    total_positive = max(int(y_sorted.sum()), 1)
    cumulative_recall = np.cumsum(y_sorted) / total_positive
    eligible = np.flatnonzero(cumulative_recall >= min_recall)
    if not len(eligible):
        return 0.0
    return float(p_sorted[eligible[0]])


def classification_metrics(task, model, scope, strategy, threshold, y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return {
        "task": task,
        "model": model,
        "scope": scope,
        "threshold_strategy": strategy,
        "threshold": threshold,
        "n": len(y_true),
        "prevalence": float(y_true.mean()),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "npv": npv,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "average_precision": average_precision_score(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
        "predicted_positive_rate": float(y_pred.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_thresholds(
    task,
    model,
    y_test,
    test_prob,
    selected_thresholds,
    scope="all",
):
    rows = [
        classification_metrics(
            task, model, scope, "default_0.5", 0.5, y_test, test_prob
        )
    ]
    for strategy, threshold in selected_thresholds.items():
        rows.append(
            classification_metrics(
                task, model, scope, strategy, threshold, y_test, test_prob
            )
        )
    return rows


def plot_calibration(task, y_true, probabilities, output_path: Path):
    fig, axis = plt.subplots(figsize=(7, 6))
    for name, probability in probabilities.items():
        observed, predicted = calibration_curve(
            y_true, probability, n_bins=10, strategy="quantile"
        )
        brier = brier_score_loss(y_true, probability)
        axis.plot(predicted, observed, marker="o", label=f"{name} (Brier={brier:.3f})")
    axis.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive proportion",
        title=f"{task} calibration",
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def stratified_bootstrap_ci(
    y_true,
    y_prob,
    threshold,
    n_bootstrap=1000,
    seed=42,
):
    """固定测试阈值，对阳性和阴性分别有放回抽样。"""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    positive = np.flatnonzero(y_true == 1)
    negative = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n_bootstrap):
        indices = np.concatenate(
            [
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True),
            ]
        )
        row = classification_metrics(
            "bootstrap",
            "bootstrap",
            "all",
            "fixed",
            threshold,
            y_true[indices],
            y_prob[indices],
        )
        records.append(row)
    frame = pd.DataFrame(records)
    metrics = [
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ]
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": classification_metrics(
                    "point", "point", "all", "fixed", threshold, y_true, y_prob
                )[metric],
                "ci_lower_95": frame[metric].quantile(0.025),
                "ci_upper_95": frame[metric].quantile(0.975),
            }
            for metric in metrics
        ]
    )

