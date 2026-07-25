"""标签转换与无数据泄漏的预处理组件。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import ILPD_FEATURES, ILPD_LOG_COLUMNS


def diabetes_binary_target(values: pd.Series) -> pd.Series:
    """CDC 标签：0 保持为阴性，糖尿病前期 1 和糖尿病 2 合并为阳性。"""
    return (values > 0).astype(int)


def ilpd_binary_target(values: pd.Series) -> pd.Series:
    """ILPD 标签：原始 1=肝病映射为 1，原始 2=健康映射为 0。"""
    return (values == 1).astype(int)


class ILPDPreprocessor(BaseEstimator, TransformerMixin):
    """在每个训练折内部拟合的 ILPD 预处理器。

    fit 阶段只使用当前训练折计算中位数和 99% 分位数；
    transform 阶段执行性别编码、缺失填补、截断和 log1p。
    将该类放进 sklearn Pipeline 可避免交叉验证数据泄漏。
    """

    def __init__(
        self,
        log_columns=tuple(ILPD_LOG_COLUMNS),
        clip_quantile=0.99,
        extreme_columns=(),
        extreme_quantile=0.99,
    ):
        self.log_columns = log_columns
        self.clip_quantile = clip_quantile
        self.extreme_columns = extreme_columns
        self.extreme_quantile = extreme_quantile

    def fit(self, X, y=None):
        frame = self._as_frame(X)
        numeric = frame.drop(columns=["Gender"]).apply(pd.to_numeric, errors="coerce")
        self.medians_ = numeric.median()
        self.upper_bounds_ = (
            numeric[list(self.log_columns)].quantile(self.clip_quantile)
            if self.clip_quantile is not None and len(self.log_columns)
            else pd.Series(np.inf, index=list(self.log_columns), dtype=float)
        )
        self.extreme_bounds_ = (
            numeric[list(self.extreme_columns)].quantile(self.extreme_quantile)
            if len(self.extreme_columns)
            else pd.Series(dtype=float)
        )
        return self

    def transform(self, X):
        frame = self._as_frame(X)
        result = frame.drop(columns=["Gender"]).apply(pd.to_numeric, errors="coerce")
        result = result.fillna(self.medians_)

        # 三项酶学指标右偏明显：先截断极端高值，再做对数变换。
        for column in self.log_columns:
            result[column] = np.log1p(
                result[column]
                .astype(float)
                .clip(lower=0, upper=float(self.upper_bounds_[column]))
            )

        gender = (
            frame["Gender"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"female": 0.0, "male": 1.0})
            .fillna(0.0)
        )
        result.insert(1, "Gender", gender.to_numpy())
        result = result[ILPD_FEATURES]
        for column in self.extreme_columns:
            result[f"{column}_extreme"] = (
                result[column] > self.extreme_bounds_[column]
            ).astype(float)
        return result.to_numpy(dtype=float)

    @staticmethod
    def _as_frame(X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X, columns=ILPD_FEATURES)
