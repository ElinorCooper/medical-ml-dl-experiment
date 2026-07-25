"""XGBoost 特征重要性和 SHAP 全局解释。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import SEED


def xgb_explanations(pipeline, X, feature_names, output_dir: Path, sample_size):
    transformed = pipeline[:-1].transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)

    rng = np.random.default_rng(SEED)
    if len(transformed) > sample_size:
        selected = rng.choice(len(transformed), sample_size, replace=False)
        transformed = transformed[selected]

    model = pipeline.named_steps["model"]
    importances = (
        pd.DataFrame(
            {"feature": feature_names, "importance": model.feature_importances_}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importances.to_csv(output_dir / "xgboost_feature_importance.csv", index=False)

    top = importances.head(15).sort_values("importance")
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.barh(top["feature"], top["importance"], color="#2f6f9f")
    axis.set(title="XGBoost feature importance", xlabel="Gain-based importance")
    fig.tight_layout()
    fig.savefig(output_dir / "xgboost_feature_importance.png", dpi=180)
    plt.close(fig)

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    shap.summary_plot(
        values,
        transformed,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.title("XGBoost SHAP summary")
    plt.tight_layout()
    plt.savefig(output_dir / "xgboost_shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(values).mean(axis=0)
    (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .to_csv(output_dir / "xgboost_shap_importance.csv", index=False)
    )
