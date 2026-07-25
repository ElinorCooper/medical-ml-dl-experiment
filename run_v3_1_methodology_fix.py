"""Run the v3.1 methodology correction without overwriting v3 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn
import torch
import xgboost

from experiment.config import SEED
from experiment.io_utils import save_json
from experiment.v31_ilpd import run_ilpd_nested_strict
from experiment.v3_diabetes import (
    run_primary_diabetes,
    run_profile_group_cv,
    run_pytorch_multiseed,
    run_xgb_label_sensitivity,
)
from experiment.v3_ilpd import run_preprocessing_ablation
from experiment.v3_interpretability import (
    run_diabetes_shap_stability,
    save_spearman_heatmaps,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the strict v3.1 medical ML methodology workflow."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data") / "datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "v3_1_methodology_fix" / "results",
    )
    parser.add_argument("--ilpd-repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--paired-bootstrap", type=int, default=2000)
    parser.add_argument("--skip-multiseed", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use one ILPD repeat and reduced bootstrap counts.",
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
            "interpretability",
            "summary",
        ],
        default="all",
    )
    return parser.parse_args()


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_run_metadata(args, bootstrap, paired_bootstrap, ilpd_repeats):
    files = [
        args.data_dir / "diabetes_train.csv",
        args.data_dir / "diabetes_test.csv",
        args.data_dir / "ilpd_train.csv",
        args.data_dir / "ilpd_test.csv",
    ]
    save_json(
        {
            "version": "v3.1_methodology_fix",
            "status": "strict threshold-transfer correction",
            "random_state": SEED,
            "test_policy": (
                "Fixed test sets are read only after model, calibration and "
                "threshold decisions are locked."
            ),
            "methodology_changes": [
                "ILPD outer validation labels are never used for thresholds.",
                "ILPD calibration and threshold are selected on outer-train inner OOF.",
                "ILPD primary evidence is the repeated outer-fold distribution.",
                "Diabetes model selection uses equivalence tolerances.",
                "Subgroup metrics include stratified bootstrap confidence intervals.",
            ],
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
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "CPU"
            ),
            "ilpd_outer_repeats": ilpd_repeats,
            "bootstrap_replicates": bootstrap,
            "paired_bootstrap_replicates": paired_bootstrap,
            "data_sha256": {path.name: file_sha256(path) for path in files},
            "run_timestamp": pd.Timestamp.now().isoformat(),
            "quick": args.quick,
        },
        args.output_dir / "run_metadata.json",
    )


def build_summary(output_dir: Path):
    frames = []
    sources = [
        (
            output_dir
            / "diabetes_confirmed"
            / "oof_model_selection_metrics.csv",
            "diabetes_confirmed_oof",
        ),
        (
            output_dir / "diabetes_confirmed" / "fixed_test_metrics.csv",
            "diabetes_confirmed_fixed_test",
        ),
        (
            output_dir / "diabetes_dysglycemia" / "fixed_test_metrics.csv",
            "diabetes_dysglycemia_fixed_test",
        ),
        (
            output_dir
            / "diabetes_clear_case_0_vs_2"
            / "fixed_test_metrics.csv",
            "diabetes_clear_case_fixed_test",
        ),
        (
            output_dir / "ilpd" / "nested_oof_model_selection.csv",
            "ilpd_strict_outer_cv",
        ),
        (
            output_dir / "ilpd" / "fixed_test_metrics.csv",
            "ilpd_fixed_test",
        ),
    ]
    for path, section in sources:
        frame = pd.read_csv(path)
        frame["section"] = section
        frames.append(frame)

    summary_dir = output_dir / "summary"
    summary_dir.mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True, sort=False).to_csv(
        summary_dir / "all_primary_metrics.csv",
        index=False,
    )
    paired = (
        output_dir
        / "diabetes_confirmed"
        / "paired_bootstrap"
        / "xgb_vs_mlp_summary.csv"
    )
    pd.read_csv(paired).to_csv(
        summary_dir / "statistical_comparisons.csv",
        index=False,
    )
    diabetes_decision = json.loads(
        (
            output_dir
            / "diabetes_confirmed"
            / "model_selection_decision_pretest.json"
        ).read_text(encoding="utf-8")
    )
    ilpd_decision = json.loads(
        (
            output_dir / "ilpd" / "model_selection_decision_pretest.json"
        ).read_text(encoding="utf-8")
    )
    save_json(
        {
            "diabetes_selected_by_oof": diabetes_decision[
                "selected_main_model_by_numeric_rule"
            ],
            "diabetes_selection_policy": diabetes_decision[
                "selection_policy"
            ],
            "ilpd_selected_by_strict_outer_cv": ilpd_decision[
                "selected_main_model"
            ],
            "test_sets_used_for_selection": False,
        },
        summary_dir / "model_selection_decision.json",
    )


def main():
    args = parse_args()
    default_output = Path("runs") / "v3_1_methodology_fix" / "results"
    if args.quick and args.output_dir == default_output:
        args.output_dir = (
            Path("runs") / "v3_1_methodology_fix" / "results_smoke"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = 100 if args.quick else args.bootstrap
    paired_bootstrap = 200 if args.quick else args.paired_bootstrap
    ilpd_repeats = 1 if args.quick else args.ilpd_repeats
    save_run_metadata(args, bootstrap, paired_bootstrap, ilpd_repeats)

    if args.phase in ("all", "diabetes_primary"):
        run_primary_diabetes(
            args.data_dir / "diabetes_train.csv",
            args.data_dir / "diabetes_test.csv",
            args.output_dir / "diabetes_confirmed",
            threshold_bootstrap_n=bootstrap,
            paired_bootstrap_n=paired_bootstrap,
            selection_policy="equivalence",
            subgroup_bootstrap_n=bootstrap,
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
        run_ilpd_nested_strict(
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
            / "XGBoost_unweighted"
            / "best_iterations.csv",
            interpretability_dir / "diabetes_shap_stability",
        )

    if args.phase in ("all", "summary"):
        build_summary(args.output_dir)
    print(f"v3.1 results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
