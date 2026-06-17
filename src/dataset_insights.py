from __future__ import annotations

import math
from dataclasses import dataclass
try:
    from .utils import ColumnGroups, infer_column_groups
except ImportError:
    from utils import ColumnGroups, infer_column_groups
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class DatasetProfile:
    dataset_name: str
    row_count: int
    column_count: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]

    missing_rate_overall: float
    missing_by_column_top: list[tuple[str, float]]  # (col, missing_pct)

    # numeric signatures
    top_variance_features: list[str]
    top_variance_values: list[float]

    # correlation signature (strings are fine)
    strong_correlations: list[tuple[str, str, float]]  # (a,b,corr)

    # label distribution (optional)
    label_column: Optional[str]
    label_distribution_top: list[tuple[str, float]]  # (label, pct)

    # anomaly rate
    outlier_rate_estimate: Optional[float] = None


def _safe_float(x: Any) -> float:
    if x is None:
        return 0.0
    try:
        if isinstance(x, float) and math.isnan(x):
            return 0.0
        f = float(x)
        if math.isnan(f) or math.isinf(f):
            return 0.0
        return f
    except Exception:
        return 0.0

def _safe_pct(x: Any) -> float:
    return _safe_float(x)



def build_dataset_profile(
    df: pd.DataFrame,
    groups: Any,
    dataset_name: str = "dataset",
    label_column: Optional[str] = None,
    label_series: Optional[pd.Series] = None,
    strong_corr_threshold: float = 0.8,
    top_k_variance: int = 8,
    top_k_missing: int = 6,
    top_k_corr_pairs: int = 8,
) -> DatasetProfile:
    numeric_cols = list(getattr(groups, "numeric", []) or [])
    categorical_cols = list(getattr(groups, "categorical", []) or [])
    datetime_cols = list(getattr(groups, "datetime", []) or [])

    row_count = int(len(df))
    column_count = int(len(df.columns))

    missing_by_col = (df.isna().mean() * 100.0).sort_values(ascending=False)
    missing_rate_overall = float(df.isna().mean().mean() * 100.0)

    missing_by_column_top = [(str(c), float(m)) for c, m in missing_by_col.head(top_k_missing).items()]

    # numeric stats
    features_numeric = df[numeric_cols].copy() if numeric_cols else pd.DataFrame(index=df.index)
    for c in features_numeric.columns:
        features_numeric[c] = pd.to_numeric(features_numeric[c], errors="coerce")

    variances = features_numeric.var(numeric_only=True).sort_values(ascending=False)
    top_variance_features = variances.head(top_k_variance).index.astype(str).tolist()
    top_variance_values = [_safe_float(v) for v in variances.head(top_k_variance).values.tolist()]

    strong_correlations: list[tuple[str, str, float]] = []
    if len(top_variance_features) >= 2:
        subset = features_numeric[top_variance_features].copy()
        corr = subset.corr()
        cols = corr.columns.tolist()
        pairs: list[tuple[str, str, float]] = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = corr.iat[i, j]
                try:
                    v_float = _safe_float(v)
                except Exception:
                    continue
                if abs(v_float) >= strong_corr_threshold:
                    pairs.append((str(cols[i]), str(cols[j]), v_float))
        strong_correlations = sorted(pairs, key=lambda x: -abs(x[2]))[:top_k_corr_pairs]

    # labels
    label_distribution_top: list[tuple[str, float]] = []
    if label_series is not None:
        try:
            d = label_series.astype(str).value_counts(normalize=True).head(6)
            label_distribution_top = [(str(idx), float(pct)) for idx, pct in d.items()]
        except Exception:
            label_distribution_top = []

    return DatasetProfile(
        dataset_name=dataset_name,
        row_count=row_count,
        column_count=column_count,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        datetime_columns=datetime_cols,
        missing_rate_overall=_safe_pct(missing_rate_overall),
        missing_by_column_top=[(c, _safe_pct(p)) for c, p in missing_by_column_top],
        top_variance_features=top_variance_features,
        top_variance_values=top_variance_values,
        strong_correlations=strong_correlations,
        label_column=label_column,
        label_distribution_top=label_distribution_top,
        outlier_rate_estimate=None,
    )


def profile_to_dict(profile: DatasetProfile) -> dict[str, Any]:
    """Convert DatasetProfile to a JSON-serializable dict.

    Many web/LLM layers expect JSON-serializable primitives only.
    """

    return {
        "dataset_name": profile.dataset_name,
        "row_count": profile.row_count,
        "column_count": profile.column_count,
        "numeric_columns": list(profile.numeric_columns),
        "categorical_columns": list(profile.categorical_columns),
        "datetime_columns": list(profile.datetime_columns),
        "missing_rate_overall": _safe_pct(profile.missing_rate_overall),
        "missing_by_column_top": [[c, _safe_pct(p)] for (c, p) in (profile.missing_by_column_top or [])],
        "top_variance_features": list(profile.top_variance_features),
        "top_variance_values": [_safe_float(x) for x in (profile.top_variance_values or [])],
        "strong_correlations": [[a, b, _safe_float(c)] for (a, b, c) in (profile.strong_correlations or [])],
        "label_column": profile.label_column,
        "label_distribution_top": [[lab, _safe_float(pct)] for (lab, pct) in (profile.label_distribution_top or [])],
        "outlier_rate_estimate": profile.outlier_rate_estimate,
    }

