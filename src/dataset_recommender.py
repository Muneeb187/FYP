from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd
try:
    from .utils import ColumnGroups, infer_column_groups
except ImportError:
    from utils import ColumnGroups, infer_column_groups

try:
  from .dataset_insights import DatasetProfile, build_dataset_profile
except ImportError:
  from dataset_insights import DatasetProfile, build_dataset_profile


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    import math

    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class Recommendation:
    source: str  # "disk" or "kaggle"
    name: str
    score: float
    reason: str
    kaggle_dataset: Optional[str] = None


def profile_to_signature(profile: DatasetProfile) -> list[float]:
    import math

    n_rows = math.log10(max(1, profile.row_count))
    n_cols = math.log10(max(1, profile.column_count))
    num_ratio = len(profile.numeric_columns) / max(1, profile.column_count)
    cat_ratio = len(profile.categorical_columns) / max(1, profile.column_count)
    dt_ratio = len(profile.datetime_columns) / max(1, profile.column_count)
    missing = profile.missing_rate_overall / 100.0

    var0 = profile.top_variance_values[0] if profile.top_variance_values else 0.0
    corr0 = abs(profile.strong_correlations[0][2]) if profile.strong_correlations else 0.0

    return [
        n_rows,
        n_cols,
        num_ratio,
        cat_ratio,
        dt_ratio,
        missing,
        math.log10(max(1e-12, var0 + 1e-12)),
        corr0,
    ]


def recommend_from_profiles(
    query_profile: DatasetProfile,
    candidate_profiles: list[tuple[str, DatasetProfile]],
    top_k: int = 8,
) -> list[Recommendation]:
    qsig = profile_to_signature(query_profile)

    scored: list[tuple[DatasetProfile, float, str]] = []

    for name, prof in candidate_profiles:
        csig = profile_to_signature(prof)
        score = _cosine_similarity(qsig, csig)
        scored.append((prof, score, name))

    scored.sort(key=lambda x: x[1], reverse=True)
    results: list[Recommendation] = []
    for prof, score, name in scored[:top_k]:
        reason = (
            "Similar schema (numeric/categorical/datetime mix) and missingness; "
            "plus overlap in variance/correlation patterns."
        )
        results.append(
            Recommendation(source="disk", name=name, score=float(score), reason=reason)
        )
    return results


def get_candidate_dataset_files(base_dir: Path) -> list[Path]:
    disk_data_dir = base_dir / "data"
    candidates: list[Path] = []
    if disk_data_dir.exists():
        for p in sorted(disk_data_dir.glob("*.csv")):
            if p.is_file():
                candidates.append(p)
        uploads_dir = disk_data_dir / "uploads"
        if uploads_dir.exists():
            for p in sorted(uploads_dir.glob("*.csv")):
                if p.is_file():
                    candidates.append(p)
    return candidates


def recommend_datasets_for_dataframe(
    df: pd.DataFrame,
    groups: Any,
    dataset_name: str,
    label_column: Optional[str] = None,
    label_series: Optional[pd.Series] = None,
    base_dir: Optional[Path] = None,
    top_k: int = 8,
) -> tuple[list[Recommendation], list[Recommendation]]:
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    query_profile = build_dataset_profile(
        df=df,
        groups=groups,
        dataset_name=dataset_name,
        label_column=label_column,
        label_series=label_series,
    )

    candidate_profiles: list[tuple[str, DatasetProfile]] = []
    for csv_path in get_candidate_dataset_files(base_dir):
        try:
            cdf = pd.read_csv(csv_path, nrows=1500, low_memory=False)
            cgroups = infer_column_groups(cdf)
            cprof = build_dataset_profile(
                df=cdf,
                groups=cgroups,
                dataset_name=csv_path.name
            )
            candidate_profiles.append((csv_path.name, cprof))
        except Exception:
            continue

    disk_recommendations = recommend_from_profiles(query_profile, candidate_profiles, top_k=top_k) if candidate_profiles else []

    colnames = [str(c).lower() for c in df.columns]
    if any(k in " ".join(colnames) for k in ["mental", "anxiety", "stress"]):
        kaggle_suggestions = [
            Recommendation(
                source="kaggle",
                name="uciml/mushroom-classification",
                score=0.45,
                reason="Mental health often correlates with mixed numeric and clinical patterns; mushroom has a similar mixed schema for testing projections.",
                kaggle_dataset="uciml/mushroom-classification",
            ),
            Recommendation(
                source="kaggle",
                name="gpreda/covid-world-vaccination-progress",
                score=0.40,
                reason="Time-series/covid-style datasets help validate temporal structure when your dataset contains dates.",
                kaggle_dataset="gpreda/covid-world-vaccination-progress",
            ),
        ]
    else:
        kaggle_suggestions = [
            Recommendation(
                source="kaggle",
                name="uciml/iris",
                score=0.42,
                reason="Classic mixed-schema dataset for validating PCA/t-SNE/UMAP behavior.",
                kaggle_dataset="uciml/iris",
            ),
            Recommendation(
                source="kaggle",
                name="hassanamin/heart-disease-prediction-dataset",
                score=0.38,
                reason="Clinical numeric+categorical patterns often align well with health datasets; useful for comparing chart patterns.",
                kaggle_dataset="hassanamin/heart-disease-prediction-dataset",
            ),
        ]

    return (disk_recommendations, kaggle_suggestions)


def recommend_visualizations(df: pd.DataFrame, groups: Any) -> dict:
    """Returns a dictionary containing recommended projection and graphs based on data characteristics."""
    rows, cols = df.shape
    num_cols = len(groups.numeric)
    
    # 1. Projection Recommendation
    if num_cols > 20 or rows > 50000:
        projection = "PCA"
        proj_reason = f"Dataset has high dimensionality or is very large ({rows} rows, {num_cols} numeric columns). PCA is much faster and reduces dimensions more efficiently for this data."
    else:
        projection = "t-SNE"
        proj_reason = f"Dataset is moderately sized ({rows} rows, {num_cols} numeric columns). t-SNE is excellent for preserving local cluster structures here."
        
    # 2. Graph Recommendations
    graphs = []
    
    if groups.categorical:
        graphs.append({
            "type": "Bar Charts",
            "reason": f"Great for comparing frequencies across categorical features like {groups.categorical[0]}.",
            "columns": groups.categorical[:3]
        })
        
    if len(groups.numeric) >= 2:
        graphs.append({
            "type": "Scatter Plots",
            "reason": f"Ideal for analyzing relationships and correlations between continuous variables like {groups.numeric[0]} and {groups.numeric[1]}.",
            "columns": groups.numeric[:3]
        })
        
    if groups.numeric and groups.categorical:
        graphs.append({
            "type": "Box Plots",
            "reason": f"Perfect for spotting outliers and distributions of numeric features ({groups.numeric[0]}) grouped by categories ({groups.categorical[0]}).",
            "columns": [groups.numeric[0], groups.categorical[0]]
        })
        
    return {
        "projection": {"name": projection, "reason": proj_reason},
        "graphs": graphs
    }