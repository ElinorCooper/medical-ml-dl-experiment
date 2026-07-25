"""v3_methodology：冻结测试集，重点改进 OOF、校准、阈值和统计推断。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import shap
import torch
import xgboost

from experiment.config import SEED
from experiment.io_utils import save_json
from experiment.v3_diabetes import (
    run_primary_diabetes,
    run_profile_group_cv,
    run_pytorch_multiseed,
    run_xgb_label_sensitivity,
)
from experiment.v3_ilpd import run_ilpd_nested, run_preprocessing_ablation
from experiment.v3_interpretability import (
    run_diabetes_shap_stability,
    save_spearman_heatmaps,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run v3 methodology experiments.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data") / "datasets"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "v3_methodology" / "results",
    )
    parser.add_argument("--ilpd-repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--paired-bootstrap", type=int, default=2000)
    parser.add_argument(
        "--skip-multiseed",
        action="store_true",
        help="Skip the five-seed PyTorch stability experiment.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced bootstrap/repeats and skip multiseed for smoke testing.",
    )
    parser.add_argument(
        "--phase",
        choices=[
            "all",
            "diabetes_primary",
            "diabetes_sensitivity",
            "diabetes_dysglycemia",
            "diabetes_clear_case",
            "pytorch_multiseed",
            "profile_group_cv",
            "ilpd",
            "ilpd_ablation",
            "summary",
            "interpretability",
        ],
        default="all",
        help="Run one resumable phase or the complete workflow.",
    )
    return parser.parse_args()


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = 100 if args.quick else args.bootstrap
    paired_bootstrap = 200 if args.quick else args.paired_bootstrap
    ilpd_repeats = 1 if args.quick else args.ilpd_repeats

    files = [
        args.data_dir / "diabetes_train.csv",
        args.data_dir / "diabetes_test.csv",
        args.data_dir / "ilpd_train.csv",
        args.data_dir / "ilpd_test.csv",
    ]
    metadata = {
        "version": "v3_methodology",
        "status": "pre-specified methodology run",
        "random_state": SEED,
        "test_policy": (
            "Fixed test sets are read only after OOF model, calibration and "
            "threshold decisions are locked; they are supplementary confirmation."
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "torch": torch.__version__,
        "shap": shap.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        ),
        "ilpd_outer_repeats": ilpd_repeats,
        "bootstrap_replicates": bootstrap,
        "paired_bootstrap_replicates": paired_bootstrap,
        "data_sha256": {path.name: file_sha256(path) for path in files},
        "run_timestamp": pd.Timestamp.now().isoformat(),
        "quick": args.quick,
    }
    save_json(metadata, args.output_dir / "run_metadata.json")

    if args.phase in ("all", "diabetes_primary"):
        run_primary_diabetes(
            args.data_dir / "diabetes_train.csv",
            args.data_dir / "diabetes_test.csv",
            args.output_dir / "diabetes_confirmed",
            threshold_bootstrap_n=bootstrap,
            paired_bootstrap_n=paired_bootstrap,
        )
    if args.phase in ("all", "diabetes_sensitivity", "diabetes_dysglycemia"):
        run_xgb_label_sensitivity(
            args.data_dir / "diabetes_train.csv",
            args.data_dir / "diabetes_test.csv",
            args.output_dir / "diabetes_dysglycemia",
            "dysglycemia",
        )
    if args.phase in ("all", "diabetes_sensitivity", "diabetes_clear_case"):
        run_xgb_label_sensitivity(
            args.data_dir / "diabetes_train.csv",
            args.data_dir / "diabetes_test.csv",
            args.output_dir / "diabetes_clear_case_0_vs_2",
            "clear_case_0_vs_2",
        )
    if args.phase == "pytorch_multiseed" or (
        args.phase == "all" and not (args.skip_multiseed or args.quick)
    ):
        run_pytorch_multiseed(
            args.data_dir / "diabetes_train.csv",
            args.data_dir / "diabetes_test.csv",
            args.output_dir / "diabetes_confirmed" / "pytorch_multiseed",
        )
    if args.phase in ("all", "profile_group_cv"):
        run_profile_group_cv(
            args.data_dir / "diabetes_train.csv",
            args.output_dir / "diabetes_confirmed" / "profile_group_cv",
        )
    if args.phase in ("all", "ilpd"):
        run_ilpd_nested(
            args.data_dir / "ilpd_train.csv",
            args.data_dir / "ilpd_test.csv",
            args.output_dir / "ilpd",
            repeats=ilpd_repeats,
            bootstrap_n=bootstrap,
        )
    if args.phase in ("all", "ilpd_ablation"):
        run_preprocessing_ablation(
            args.data_dir / "ilpd_train.csv",
            args.output_dir / "ilpd" / "preprocessing_ablation",
            repeats=ilpd_repeats,
        )
    if args.phase in ("all", "interpretability"):
        interpretability_dir = args.output_dir / "interpretability"
        save_spearman_heatmaps(
            args.data_dir / "diabetes_train.csv",
            args.data_dir / "ilpd_train.csv",
            interpretability_dir / "correlations",
        )
        run_diabetes_shap_stability(
            args.data_dir / "diabetes_train.csv",
            args.output_dir
            / "diabetes_confirmed"
            / "xgboost_training_curves"
            / "XGBoost_weighted"
            / "best_iterations.csv",
            interpretability_dir / "diabetes_shap_stability",
        )

    if args.phase not in ("all", "summary"):
        print(
            f"v3_methodology phase '{args.phase}' saved to: "
            f"{args.output_dir.resolve()}"
        )
        return

    primary_oof = pd.read_csv(
        args.output_dir / "diabetes_confirmed" / "oof_model_selection_metrics.csv"
    )
    primary_oof["section"] = "diabetes_confirmed_oof"
    primary_test = pd.read_csv(
        args.output_dir / "diabetes_confirmed" / "fixed_test_metrics.csv"
    )
    primary_test["section"] = "diabetes_confirmed_fixed_test"
    dysglycemia = pd.read_csv(
        args.output_dir / "diabetes_dysglycemia" / "fixed_test_metrics.csv"
    )
    clear_case = pd.read_csv(
        args.output_dir / "diabetes_clear_case_0_vs_2" / "fixed_test_metrics.csv"
    )
    ilpd_oof = pd.read_csv(
        args.output_dir / "ilpd" / "nested_oof_model_selection.csv"
    )
    ilpd_oof["section"] = "ilpd_nested_oof"
    ilpd_test = pd.read_csv(args.output_dir / "ilpd" / "fixed_test_metrics.csv")
    ilpd_test["section"] = "ilpd_fixed_test"
    summary_dir = args.output_dir / "summary"
    summary_dir.mkdir(exist_ok=True)
    pd.concat(
        [primary_oof, primary_test, dysglycemia, clear_case, ilpd_oof, ilpd_test],
        ignore_index=True,
        sort=False,
    ).to_csv(summary_dir / "all_primary_metrics.csv", index=False)
    paired_path = (
        args.output_dir
        / "diabetes_confirmed"
        / "paired_bootstrap"
        / "xgb_vs_mlp_summary.csv"
    )
    pd.read_csv(paired_path).to_csv(
        summary_dir / "statistical_comparisons.csv", index=False
    )
    save_json(
        {
            "diabetes_selected_by_oof": json.loads(
                (
                    args.output_dir
                    / "diabetes_confirmed"
                    / "model_selection_decision_pretest.json"
                ).read_text(encoding="utf-8")
            )["selected_main_model_by_numeric_rule"],
            "ilpd_selected_by_nested_oof": json.loads(
                (
                    args.output_dir
                    / "ilpd"
                    / "model_selection_decision_pretest.json"
                ).read_text(encoding="utf-8")
            )["selected_main_model"],
            "test_sets_used_for_selection": False,
            "interpretation": (
                "Use OOF/nested OOF as primary evidence and fixed test sets as "
                "supplementary confirmation."
            ),
        },
        summary_dir / "model_selection_decision.json",
    )
    print(f"v3_methodology saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
