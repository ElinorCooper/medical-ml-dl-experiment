"""统一指标计算和模型比较图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def metrics_row(task, model_name, y_true, y_prob, seconds):
    """使用统一的 0.5 阈值计算分类指标，同时保留无阈值指标。"""
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "task": task,
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fit_seconds": seconds,
    }


def plot_curves(task, y_true, probabilities, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, probability in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, probability)
        precision, recall, _ = precision_recall_curve(y_true, probability)
        axes[0].plot(
            fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, probability):.3f})"
        )
        axes[1].plot(
            recall,
            precision,
            label=f"{name} (AP={average_precision_score(y_true, probability):.3f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].axhline(y_true.mean(), color="k", linestyle="--", alpha=0.5)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    fig.suptitle(f"{task} test-set performance")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_pr_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(task, y_true, probabilities, output_dir: Path):
    count = len(probabilities)
    fig, axes = plt.subplots(1, count, figsize=(4 * count, 4), squeeze=False)
    for axis, (name, probability) in zip(axes[0], probabilities.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            (probability >= 0.5).astype(int),
            display_labels=["Negative", "Positive"],
            colorbar=False,
            ax=axis,
        )
        axis.set_title(name)
    fig.suptitle(f"{task} confusion matrices (threshold=0.5)")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

