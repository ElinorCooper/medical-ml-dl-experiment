"""相关性与跨折 SHAP 排名稳定性分析。"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .config import DIABETES_TARGET, ILPD_TARGET, SEED
from .v3_diabetes import _xgb_parameters, diabetes_target


def save_spearman_heatmaps(diabetes_path: Path, ilpd_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    diabetes = pd.read_csv(diabetes_path).drop(columns=[DIABETES_TARGET])
    ilpd = pd.read_csv(ilpd_path).drop(columns=[ILPD_TARGET])
    ilpd["Gender"] = ilpd["Gender"].map({"Female": 0.0, "Male": 1.0})
    for name, frame in (("diabetes", diabetes), ("ilpd", ilpd)):
        correlation = frame.corr(method="spearman")
        correlation.to_csv(output_dir / f"{name}_spearman_correlation.csv")
        size = 12 if name == "diabetes" else 8
        fig, axis = plt.subplots(figsize=(size, size))
        image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        axis.set_xticks(range(len(correlation.columns)))
        axis.set_yticks(range(len(correlation.columns)))
        axis.set_xticklabels(correlation.columns, rotation=90, fontsize=7)
        axis.set_yticklabels(correlation.columns, fontsize=7)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_title(f"{name.title()} Spearman correlations")
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_spearman_heatmap.png", dpi=180)
        plt.close(fig)


def run_diabetes_shap_stability(
    train_path: Path,
    best_iterations_path: Path,
    output_dir: Path,
    sample_size=1000,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(train_path)
    X = data.drop(columns=[DIABETES_TARGET])
    y = diabetes_target(data[DIABETES_TARGET], "confirmed")
    iterations = pd.read_csv(best_iterations_path)["best_iteration"].astype(int).tolist()
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    importance_rows = []
    for fold, (train_index, valid_index) in enumerate(splitter.split(X, y), start=1):
        imputer = SimpleImputer(strategy="median")
        train_array = imputer.fit_transform(X.iloc[train_index])
        valid_array = imputer.transform(X.iloc[valid_index])
        fold_y = y.iloc[train_index]
        ratio = float((fold_y == 0).sum() / (fold_y == 1).sum())
        params = _xgb_parameters(ratio)
        params.pop("early_stopping_rounds")
        params["n_estimators"] = iterations[fold - 1]
        model = XGBClassifier(**params)
        model.fit(train_array, fold_y, verbose=False)
        if len(valid_array) > sample_size:
            selected = rng.choice(len(valid_array), sample_size, replace=False)
            valid_array = valid_array[selected]
        values = shap.TreeExplainer(model).shap_values(valid_array)
        mean_abs = np.abs(values).mean(axis=0)
        for feature, value in zip(X.columns, mean_abs):
            importance_rows.append(
                {"fold": fold, "feature": feature, "mean_abs_shap": value}
            )
    importance = pd.DataFrame(importance_rows)
    importance.to_csv(output_dir / "fold_shap_importance.csv", index=False)
    pivot = importance.pivot(index="feature", columns="fold", values="mean_abs_shap")
    pair_rows = []
    for fold_a, fold_b in combinations(pivot.columns, 2):
        rank_a = pivot[fold_a].rank()
        rank_b = pivot[fold_b].rank()
        spearman = float(np.corrcoef(rank_a, rank_b)[0, 1])
        top_a = set(pivot[fold_a].nlargest(10).index)
        top_b = set(pivot[fold_b].nlargest(10).index)
        jaccard = len(top_a & top_b) / len(top_a | top_b)
        pair_rows.append(
            {
                "fold_a": int(fold_a),
                "fold_b": int(fold_b),
                "spearman_rank_correlation": spearman,
                "top10_jaccard": jaccard,
            }
        )
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(output_dir / "pairwise_shap_stability.csv", index=False)
    pd.DataFrame(
        {
            "metric": ["spearman_rank_correlation", "top10_jaccard"],
            "mean": [
                pairs["spearman_rank_correlation"].mean(),
                pairs["top10_jaccard"].mean(),
            ],
            "std": [
                pairs["spearman_rank_correlation"].std(ddof=1),
                pairs["top10_jaccard"].std(ddof=1),
            ],
            "min": [
                pairs["spearman_rank_correlation"].min(),
                pairs["top10_jaccard"].min(),
            ],
            "max": [
                pairs["spearman_rank_correlation"].max(),
                pairs["top10_jaccard"].max(),
            ],
        }
    ).to_csv(output_dir / "shap_stability_summary.csv", index=False)

