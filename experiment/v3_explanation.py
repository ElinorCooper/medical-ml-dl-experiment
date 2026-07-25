"""v3 局部 SHAP：使用正式医学阈值并同时保存原始值。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def save_threshold_consistent_local_shap(
    pipeline,
    X,
    y,
    raw_probability,
    classification_probability,
    threshold,
    output_dir: Path,
    target_recall=0.90,
    units=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, dtype=int)
    raw_probability = np.asarray(raw_probability, dtype=float)
    classification_probability = np.asarray(classification_probability, dtype=float)
    predicted = (classification_probability >= threshold).astype(int)
    cases = {}
    for name, mask in {
        "true_positive": (y == 1) & (predicted == 1),
        "false_negative": (y == 1) & (predicted == 0),
    }.items():
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        cases[name] = int(
            indices[
                np.argmax(classification_probability[indices])
                if name == "true_positive"
                else np.argmin(classification_probability[indices])
            ]
        )

    transformed = pipeline[:-1].transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    model = pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(model)
    values = explainer(transformed)
    feature_names = list(X.columns)
    values.feature_names = feature_names
    units = units or {}

    summary_rows = []
    for case_name, index in cases.items():
        shap.plots.waterfall(values[index], max_display=12, show=False)
        plt.title(
            f"{case_name.replace('_', ' ').title()} | "
            f"p={classification_probability[index]:.3f} | "
            f"threshold={threshold:.3f} | target recall={target_recall:.2f}"
        )
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_waterfall_{case_name}.png", dpi=180)
        plt.close()

        case_frame = pd.DataFrame(
            {
                "feature": feature_names,
                "raw_value": [X.iloc[index][name] for name in feature_names],
                "unit_or_encoding": [units.get(name, "") for name in feature_names],
                "model_input_value": transformed[index],
                "shap_value": values[index].values,
            }
        )
        case_frame["direction"] = np.where(
            case_frame["shap_value"] >= 0,
            "increases model output",
            "decreases model output",
        )
        case_frame["abs_shap"] = case_frame["shap_value"].abs()
        case_frame.sort_values("abs_shap", ascending=False).to_csv(
            output_dir / f"clinical_values_{case_name}.csv", index=False
        )
        summary_rows.append(
            {
                "case": case_name,
                "row_index": index,
                "true_label": int(y[index]),
                "predicted_label": int(predicted[index]),
                "raw_model_score": raw_probability[index],
                "calibrated_probability": classification_probability[index],
                "classification_threshold": threshold,
                "target_recall": target_recall,
            }
        )
    pd.DataFrame(summary_rows).to_csv(output_dir / "local_case_summary.csv", index=False)
    (output_dir / "DISCLAIMER.txt").write_text(
        "These explanations describe associations and contributions to model "
        "output. They do not establish causality and do not constitute medical "
        "diagnosis or treatment advice.",
        encoding="utf-8",
    )

