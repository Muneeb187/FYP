import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import json
import plotly
import pandas as pd

try:
    from .utils import match_columns, get_numeric_columns, get_categorical_columns
except ImportError:
    from utils import match_columns, get_numeric_columns, get_categorical_columns


def pca_2d(df, cols):
    if len(cols) < 2:
        return None

    df_clean = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if df_clean.shape[1] < 2 or df_clean.empty:
        return None

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean)

    pca = PCA(n_components=2)
    components = pca.fit_transform(scaled)

    fig = px.scatter(x=components[:, 0], y=components[:, 1],
                     title=f"PCA 2D ({cols[0]}, {cols[1]})")

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def outlier_plot(df, col):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    fig = px.box(df, y=col, title=f"Outliers - {col}")

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def waterfall_plot(df, col):
    counts = df[col].value_counts()

    fig = px.bar(x=counts.index, y=counts.values,
                 title=f"Waterfall (Category Count) - {col}")

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def generate_comparisons(df1, df2):
    results = {}

    matched = match_columns(df1, df2)

    num1 = get_numeric_columns(df1)
    num2 = get_numeric_columns(df2)

    cat1 = get_categorical_columns(df1)
    cat2 = get_categorical_columns(df2)

    # 🔥 PCA 2D (ONLY numeric match)
    common_numeric = [(c1, c2) for c1, c2 in matched if c1 in num1 and c2 in num2]

    if len(common_numeric) >= 2:
        cols1 = [c1 for c1, _ in common_numeric[:2]]
        cols2 = [c2 for _, c2 in common_numeric[:2]]

        results["pca_2d"] = {
            "graph1": pca_2d(df1, cols1),
            "graph2": pca_2d(df2, cols2),
            "cols": {"left": cols1, "right": cols2}
        }

    # 🔥 Outliers
    outlier_results = []
    for c1, c2 in matched:
        if c1 in num1 and c2 in num2:
            outlier_results.append({
                "col": c1,
                "graph1": outlier_plot(df1, c1),
                "graph2": outlier_plot(df2, c2)
            })

    if outlier_results:
        results["outliers"] = outlier_results

    # 🔥 Waterfall (categorical)
    water_results = []
    for c1, c2 in matched:
        if c1 in cat1 and c2 in cat2:
            water_results.append({
                "col": c1,
                "graph1": waterfall_plot(df1, c1),
                "graph2": waterfall_plot(df2, c2)
            })

    if water_results:
        results["waterfall"] = water_results

    return results