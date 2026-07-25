"""命令行入口：依次运行糖尿病和 ILPD 两条实验分支。"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from experiment.diabetes import run as run_diabetes
from experiment.ilpd import run as run_ilpd


def parse_args():
    parser = argparse.ArgumentParser(description="Run diabetes and ILPD experiments.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data") / "datasets"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "v1_baseline" / "results",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller estimators for a fast smoke test.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    diabetes_metrics = run_diabetes(args.data_dir, args.output_dir, args.quick)
    ilpd_metrics = run_ilpd(args.data_dir, args.output_dir, args.quick)
    combined = pd.concat([diabetes_metrics, ilpd_metrics], ignore_index=True)
    combined.to_csv(args.output_dir / "all_test_metrics.csv", index=False)

    print(combined.to_string(index=False))
    print(f"\nArtifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
