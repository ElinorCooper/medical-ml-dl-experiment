"""结果保存和数据质量摘要。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def save_json(value, path: Path):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def dataset_summary(train, test, target, mapped_train, mapped_test):
    """记录规模、缺失、重复、跨集合精确重叠和标签比例。"""
    train_hashes = set(pd.util.hash_pandas_object(train, index=False).to_numpy())
    test_hashes = pd.util.hash_pandas_object(test, index=False).to_numpy()
    return {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "train_missing_by_column": train.isna().sum().astype(int).to_dict(),
        "test_missing_by_column": test.isna().sum().astype(int).to_dict(),
        "train_duplicate_rows": int(train.duplicated().sum()),
        "test_duplicate_rows": int(test.duplicated().sum()),
        "test_rows_exactly_present_in_train": int(
            np.fromiter((value in train_hashes for value in test_hashes), dtype=bool).sum()
        ),
        "original_train_target_counts": train[target].value_counts(dropna=False).to_dict(),
        "binary_train_target_counts": mapped_train.value_counts().sort_index().to_dict(),
        "binary_test_target_counts": mapped_test.value_counts().sort_index().to_dict(),
        "binary_train_positive_rate": float(mapped_train.mean()),
        "binary_test_positive_rate": float(mapped_test.mean()),
    }

