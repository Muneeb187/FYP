from __future__ import annotations

import argparse
try:
    from .dashboard_template import build_dashboard_html
except ImportError:
    from dashboard_template import build_dashboard_html
import json
try:
    from .utils import ColumnGroups, infer_column_groups, read_csv_with_fallback
except ImportError:
    from utils import ColumnGroups, infer_column_groups, read_csv_with_fallback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import plot
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import plotly.express as px


def _safe_key(prefix: str, name: str, existing: set[str]) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
    base = f"{prefix}_{safe or 'col'}"
    key = base
    i = 2
    while key in existing:
        key = f"{base}_{i}"
        i += 1
    return key


def generate_auto_insights(features: pd.DataFrame, source: pd.DataFrame, groups: ColumnGroups, labels: pd.Series) -> str:
    pieces = []
    missing = source.isna().mean() * 100
    high = missing[missing > 20].sort_values(ascending=False)
    if not high.empty:
        pieces.append(f"<p><strong>High missing rate:</strong> {', '.join([f'{c} ({v:.1f}%)' for c,v in high.items()])}</p>")

    var = features.var(numeric_only=True).sort_values(ascending=False).head(6)
    if not var.empty:
        pieces.append(f"<p><strong>Top variance features:</strong> {', '.join(var.index.tolist())}</p>")

    try:
        top = features.var(numeric_only=True).head(30).index.tolist()
        corr = features[top].corr()
        pairs = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = corr.iat[i, j]
                try:
                    v_float = float(cast(float, v))
                except Exception:
                    continue
                if abs(v_float) >= 0.8:
                    pairs.append((cols[i], cols[j], v_float))
        if pairs:
            pairs = sorted(pairs, key=lambda x: -abs(x[2]))[:8]
            pieces.append("<p><strong>Strong correlations:</strong></p><ul>")
            for a,b,v in pairs:
                pieces.append(f"<li>{a} &harr; {b}: {v:.2f}</li>")
            pieces.append("</ul>")
    except Exception:
        pass

    if labels is not None and len(labels) > 0:
        try:
            d = labels.value_counts(normalize=True).head(6)
            pieces.append(f"<p><strong>Label distribution:</strong> {', '.join([f'{idx} ({pct:.0%})' for idx,pct in d.items()])}</p>")
        except Exception:
            pass

    try:
        try:
            from .dataset_recommender import recommend_visualizations, recommend_datasets_for_dataframe
        except ImportError:
            from dataset_recommender import recommend_visualizations, recommend_datasets_for_dataframe
        viz = recommend_visualizations(features, groups)
        pieces.append("<hr/><p><strong>Visual Recommendations</strong></p>")
        pieces.append(f"<p><strong>Projection:</strong> {viz['projection']['name']} &mdash; {viz['projection']['reason']}</p>")
        if viz['graphs']:
            pieces.append("<ul>")
            for g in viz['graphs']:
                pieces.append(f"<li><strong>{g['type']}:</strong> {g['reason']} (Uses: {', '.join(g['columns'])})</li>")
            pieces.append("</ul>")
            
        _, kaggle = recommend_datasets_for_dataframe(features, groups, "dashboard_data")
        if kaggle:
            pieces.append("<hr/><p><strong>Recommended Datasets</strong></p><ul>")
            for k in kaggle:
                dataset_path = k.kaggle_dataset or k.name
                pieces.append(f"<li><a href='https://kaggle.com/datasets/{dataset_path}' target='_blank'>{k.name}</a></li>")
            pieces.append("</ul>")
    except Exception:
        pass

    if not pieces:
        return "<p>No automatic insights could be generated.</p>"

    return "".join(pieces)




def generate_dashboard(
    input_csv: Optional[Path],
    label_col: Optional[str],
    max_rows: Optional[int],
    random_state: int,
    projection: str,
    umap_neighbors: int,
    umap_min_dist: float,
    output: Path,
    kaggle_dataset: Optional[str] = None,
    filter_column: Optional[str] = None,
    filter_value: Optional[str] = None,
    sort_column: Optional[str] = None,
    sort_direction: str = "asc",
) -> Path:
    selected_label = None
    labels = pd.Series(dtype="object")
    if input_csv is None:
        from sklearn.datasets import load_iris
        d = load_iris(as_frame=True)
        target = getattr(d, "target", None)
        frame = getattr(d, "frame", None)
        if frame is not None:
            frame = frame.copy()
        else:
            try:
                data, target_tuple = d
                frame = pd.DataFrame(data)
                target = target_tuple
            except Exception:
                frame = pd.DataFrame(getattr(d, "data", []))
        if target is not None and "target" not in frame.columns and len(target) == len(frame):
            frame = frame.copy()
            frame["target"] = target
        frame = frame.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
        if 'target' in frame.columns:
            selected_label = 'target'
            labels = frame['target'].astype(str)
            frame = frame.drop(columns=['target'])
        else:
            labels = pd.Series(['unlabeled'] * len(frame))
    else:
        frame = read_csv_with_fallback(input_csv)
        if max_rows is not None and len(frame) > max_rows:
            frame = frame.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

        selected_label = None
        if label_col and label_col in frame.columns:
            selected_label = label_col
        else:
            for c in frame.columns:
                if c.lower() in {'label','target','class','y','category','species'}:
                    selected_label = c
                    break

        if selected_label is not None:
            labels = frame[selected_label].astype(str)
            frame = frame.drop(columns=[selected_label])
        else:
            labels = pd.Series(['unlabeled'] * len(frame))

    if filter_column:
        filter_column = filter_column.strip()
    if filter_value is not None:
        filter_value = str(filter_value).strip()
    if sort_column:
        sort_column = sort_column.strip()
    sort_direction = (sort_direction or "asc").strip().lower()

    if filter_column and filter_value and filter_value != "__all__":
        filter_values = [v.strip() for v in filter_value.split("|") if v.strip()]
        if filter_values:
            if selected_label and filter_column == selected_label:
                mask = labels.astype(str).isin(filter_values)
            elif filter_column in frame.columns:
                mask = frame[filter_column].astype(str).isin(filter_values)
            else:
                mask = None
            if mask is not None:
                frame = frame.loc[mask].reset_index(drop=True)
                labels = labels.loc[mask].reset_index(drop=True)

    if sort_column:
        if selected_label and sort_column == selected_label:
            sort_series = labels.astype(str)
        elif sort_column in frame.columns:
            sort_series = frame[sort_column]
        else:
            sort_series = None
        if sort_series is not None and not sort_series.empty:
            ascending = sort_direction != "desc"
            if pd.api.types.is_numeric_dtype(sort_series):
                sort_key = pd.to_numeric(sort_series, errors='coerce')
            else:
                dt = pd.to_datetime(sort_series, errors='coerce', utc=True)
                if dt.notna().any():
                    sort_key = dt
                else:
                    sort_key = sort_series.astype(str)
            order = sort_key.sort_values(ascending=ascending, kind='mergesort').index
            frame = frame.loc[order].reset_index(drop=True)
            labels = labels.loc[order].reset_index(drop=True)

    source_frame = frame.copy()
    if selected_label is not None:
        source_frame[selected_label] = labels # Add back for the data table
        
    groups = infer_column_groups(frame)

    # build numeric feature matrix
    features = pd.DataFrame(index=frame.index)
    for col in frame.columns:
        s = frame[col]
        if col in groups.numeric:
            features[col] = pd.to_numeric(s, errors='coerce')
        elif col in groups.datetime:
            dt = groups.datetime_parsed.get(col)
            if dt is None:
                dt = pd.to_datetime(s, errors="coerce", utc=True)
            # Use error='ignore' with view or astype
            features[col] = dt.astype('int64', errors='ignore').astype(float)
        else:
            codes, _ = pd.factorize(s.fillna('<missing>').astype(str), sort=True)
            features[col] = codes.astype(float)

    features = features.replace([np.inf, -np.inf], np.nan).fillna(features.median(numeric_only=True)).fillna(0.0)

    # embeddings
    if features.shape[0] == 0 or features.shape[1] == 0:
        x = np.zeros((len(features), 0))
        pca_2d = np.zeros((len(features), 2))
    else:
        scaler = StandardScaler()
        x = scaler.fit_transform(features)
        pca_2d = PCA(n_components=min(2, x.shape[1])).fit_transform(x) if x.size else np.zeros((len(features), 2))

    # Projection (sampled)
    sample_idx = np.arange(len(features)) if len(features) <= 2000 else np.random.default_rng(random_state).choice(len(features), size=2000, replace=False)
    x_sample = x[sample_idx]
    perp = max(1, min(30, (len(x_sample) - 1) // 3))
    try:
        if projection == 'umap':
            try:
                import umap
                tsne_2d = umap.UMAP(n_neighbors=umap_neighbors, min_dist=umap_min_dist, random_state=random_state).fit_transform(x_sample)
            except ImportError:
                tsne_2d = TSNE(n_components=2, perplexity=perp, learning_rate='auto', init='pca', random_state=random_state).fit_transform(x_sample)
        else:
            tsne_2d = TSNE(n_components=2, perplexity=perp, learning_rate='auto', init='pca', random_state=random_state).fit_transform(x_sample)
    except Exception:
        tsne_2d = PCA(n_components=2).fit_transform(x_sample)

    # Anomaly detection
    if len(features) >= 2:
        iso = IsolationForest(contamination='auto', random_state=random_state)
        preds = iso.fit_predict(x)
        anomaly_mask = preds == -1
    else:
        anomaly_mask = np.zeros(len(features), dtype=bool)

    # Figures
    figs = {}
    color_seq = px.colors.qualitative.Plotly + px.colors.qualitative.Dark24
    
    # helper for layout
    def base_layout(fig, h=400):
        fig.update_layout(height=h, autosize=True, margin=dict(l=10, r=10, t=40, b=10), template='plotly_white')
        return fig

    numeric_cols = groups.numeric
    cat_cols = groups.categorical
    dt_cols = groups.datetime
    sample_frame = frame.iloc[sample_idx].copy()
    sample_features = features.iloc[sample_idx].copy()
    sample_labels = labels.iloc[sample_idx].copy()

    def _find_lat_lon_cols(columns):
        lat_col = None
        lon_col = None
        for col in columns:
            cl = col.lower()
            if lat_col is None and (cl == 'lat' or 'latitude' in cl or cl.endswith('_lat')):
                lat_col = col
            if lon_col is None and (cl in {'lon', 'lng', 'long', 'longitude'} or 'longitude' in cl or cl.endswith('_lon') or cl.endswith('_lng')):
                lon_col = col
        return lat_col, lon_col

    def _find_location_col(columns):
        for col in columns:
            cl = col.lower()
            if cl in {'country', 'country_name', 'nation'}:
                return col, 'country names'
            if cl in {'iso3', 'iso_alpha', 'iso_alpha_3', 'iso_code', 'country_code'}:
                return col, 'ISO-3'
            if 'state' in cl:
                return col, 'USA-states'
            if cl in {'region', 'province'}:
                return col, 'country names'
        return None, None

    def _top_categories(series, max_items=8):
        return series.value_counts().head(max_items)

    fallback_numeric_cols = numeric_cols if numeric_cols else features.columns.tolist()
    fallback_num_col = fallback_numeric_cols[0] if fallback_numeric_cols else None

    def _bin_series(series, bins=6):
        ser = pd.to_numeric(series, errors='coerce')
        if ser.dropna().nunique() <= 1:
            return pd.Series(['All'] * len(series), index=series.index)
        unique = max(2, min(bins, ser.dropna().nunique()))
        try:
            binned = pd.qcut(ser, q=unique, duplicates='drop')
        except Exception:
            binned = pd.cut(ser, bins=unique, duplicates='drop')
        return binned.astype(str)

    def _build_categorical_frame(min_cols=1):
        data = {}
        names = []
        for col in cat_cols:
            if col not in data:
                data[col] = frame[col].astype(str)
                names.append(col)
                if len(names) >= min_cols:
                    return names, pd.DataFrame(data)
        if labels is not None and labels.nunique() > 1:
            data['Label'] = labels.astype(str)
            names.append('Label')
            if len(names) >= min_cols:
                return names, pd.DataFrame(data)
        for col in fallback_numeric_cols:
            if len(names) >= min_cols:
                break
            if col in features.columns:
                name = f'{col}_bin'
                data[name] = _bin_series(features[col])
                names.append(name)
        if not data:
            return [], pd.DataFrame()
        return names, pd.DataFrame(data)

    # 1. PCA 2D
    try:
        df_pca = pd.DataFrame(pca_2d[:, :2], columns=['PC1', 'PC2'])
        df_pca['Label'] = labels.values
        fig_pca = px.scatter(df_pca, x='PC1', y='PC2', color='Label', title='PCA 2D Projection', color_discrete_sequence=color_seq)
        figs['pca_2d'] = base_layout(fig_pca)
    except Exception:
        pass

    # 2. t-SNE / UMAP 2D
    try:
        proj_name = projection.upper() if projection in ['umap', 'tsne'] else 'Projection'
        tsne_array = np.asarray(tsne_2d)
        df_tsne = pd.DataFrame(tsne_array, columns=['Dim1', 'Dim2'])
        df_tsne['Label'] = labels.iloc[sample_idx].values
        fig_tsne = px.scatter(df_tsne, x='Dim1', y='Dim2', color='Label', title=f'{proj_name} 2D (Sampled)', color_discrete_sequence=color_seq)
        figs[f'{projection}_2d'] = base_layout(fig_tsne)
    except Exception:
        pass

    # 3. Correlation Heatmap
    top_vars = []
    try:
        top_vars = features.var(numeric_only=True).sort_values(ascending=False).head(30).index.tolist()
        if len(top_vars) > 1:
            corr = features[top_vars].corr()
            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', title='Correlation Heatmap')
            figs['correlation_heatmap'] = base_layout(fig_corr, 500)
    except Exception:
        pass

    # 4. Outliers
    try:
        df_out = pd.DataFrame(pca_2d[:, :2], columns=['PC1', 'PC2'])
        df_out['Status'] = np.where(anomaly_mask, 'Outlier', 'Inlier')
        fig_out = px.scatter(df_out, x='PC1', y='PC2', color='Status', color_discrete_map={'Inlier': '#3498db', 'Outlier': '#e74c3c'}, title='Outlier Detection (Isolation Forest)')
        figs['outliers'] = base_layout(fig_out)
    except Exception:
        pass

    # 5. Parallel Coordinates
    try:
        top_feat_count = min(8, features.shape[1])
        top_feats = features.var(numeric_only=True).sort_values(ascending=False).head(top_feat_count).index.tolist()
        if len(top_feats) > 1:
            sample_n = min(800, len(features))
            idxs = np.random.default_rng(random_state).choice(len(features), size=sample_n, replace=False)
            para_df = features.iloc[idxs][top_feats].copy()
            lab_sample = labels.iloc[idxs].astype(str)
            codes, _ = pd.factorize(lab_sample)
            para_df['Label_Code'] = codes
            fig_para = px.parallel_coordinates(para_df, color='Label_Code', color_continuous_scale=px.colors.diverging.Tealrose, title='Parallel Coordinates')
            figs['parallel_coordinates'] = base_layout(fig_para)
    except Exception:
        pass

    # 6. Categorical Distributions (Pie)
    try:
        for col in groups.categorical[:4]:
            val_counts = frame[col].value_counts().reset_index()
            val_counts.columns = [col, 'Count']
            fig_pie = px.pie(val_counts, names=col, values='Count', title=f'Distribution of {col}', hole=0.4, color_discrete_sequence=color_seq)
            figs[_safe_key('pie', col, set(figs.keys()))] = base_layout(fig_pie)
    except Exception:
        pass

    # 7. Numeric Feature Distributions (Violin/Box)
    try:
        mini_count = min(6, len(groups.numeric))
        existing = set(figs.keys())
        for col in groups.numeric[:mini_count]:
            ser = pd.to_numeric(frame[col], errors='coerce').dropna()
            if ser.empty:
                continue
            fig_violin = px.violin(y=ser, box=True, points='all', title=f'Distribution - {col}', color_discrete_sequence=[color_seq[len(existing) % len(color_seq)]])
            key = _safe_key('dist', col, existing)
            existing.add(key)
            figs[key] = base_layout(fig_violin)
    except Exception:
        pass

    # MORE UNIQUE GRAPHS ADDED BELOW

    # 8. Feature Importance / Variance Bar Chart
    try:
        top_var_feats = features.var(numeric_only=True).sort_values(ascending=False).head(10)
        if not top_var_feats.empty:
            df_var = top_var_feats.reset_index()
            df_var.columns = ['Feature', 'Variance']
            fig_var_bar = px.bar(df_var, x='Feature', y='Variance', title='Top Features by Variance', color='Variance', color_continuous_scale='Viridis')
            figs['variance_bar'] = base_layout(fig_var_bar)
    except Exception:
        pass

    # 9. 2D Density Contour
    try:
        if len(top_vars) >= 2:
            fig_contour = px.density_contour(features.iloc[sample_idx], x=top_vars[0], y=top_vars[1], title=f'2D Density Contour ({top_vars[0]} vs {top_vars[1]})', marginal_x="histogram", marginal_y="histogram")
            figs['density_contour'] = base_layout(fig_contour, 500)
    except Exception:
        pass
        
    # 10. Radar Chart (Average by Label for top numeric features)
    try:
        if len(groups.numeric) >= 3 and 1 < len(labels.unique()) <= 10:
            top_num = features.var(numeric_only=True).sort_values(ascending=False).head(6).index.tolist()
            df_radar = features[top_num].copy()
            df_radar['Label'] = labels.values
            radar_agg = df_radar.groupby('Label').mean().reset_index()
            
            # Normalize for radar
            for col in top_num:
                max_val = radar_agg[col].max()
                if max_val != 0:
                    radar_agg[col] = radar_agg[col] / max_val
                    
            radar_melt = radar_agg.melt(id_vars=['Label'], value_vars=top_num, var_name='Feature', value_name='Normalized Mean')
            fig_radar = px.line_polar(radar_melt, r='Normalized Mean', theta='Feature', color='Label', line_close=True, title='Radar Chart (Class Averages)')
            figs['radar_chart'] = base_layout(fig_radar)
    except Exception:
        pass

    # 11. 3D Scatter (Top 3 numeric)
    try:
        top_num = features.var(numeric_only=True).sort_values(ascending=False).head(3).index.tolist()
        if len(top_num) >= 3:
            df_3d = features.iloc[sample_idx][top_num].copy()
            df_3d['Label'] = labels.iloc[sample_idx].values
            fig_3d = px.scatter_3d(df_3d, x=top_num[0], y=top_num[1], z=top_num[2], color='Label', title='3D Scatter Plot (Top 3 Features)', color_discrete_sequence=color_seq)
            fig_3d.update_traces(marker=dict(size=4))
            figs['3d_scatter'] = base_layout(fig_3d, 500)
    except Exception:
        pass

    # 12. Histogram with Marginal Box
    try:
        if len(groups.numeric) > 0:
            col = groups.numeric[0]
            df_hist = features.iloc[sample_idx].copy()
            df_hist['Label'] = labels.iloc[sample_idx].values
            fig_hist = px.histogram(df_hist, x=col, color='Label', marginal='box', title=f'Histogram w/ Marginals ({col})', color_discrete_sequence=color_seq)
            figs['hist_marginal'] = base_layout(fig_hist)
    except Exception:
        pass
        
    # 13. Box Plot Comparing Multiple Numerical Features
    try:
        top_num = features.var(numeric_only=True).sort_values(ascending=False).head(5).index.tolist()
        if len(top_num) > 1:
            df_box = features.iloc[sample_idx][top_num].melt(var_name='Feature', value_name='Value')
            # scale values for comparison
            df_box['Value'] = StandardScaler().fit_transform(df_box[['Value']])
            fig_multi_box = px.box(df_box, x='Feature', y='Value', color='Feature', title='Feature Comparison (Standardized)', color_discrete_sequence=color_seq)
            figs['multi_feature_box'] = base_layout(fig_multi_box)
    except Exception:
        pass

    # 14. Area Chart
    try:
        if numeric_cols:
            num_col = numeric_cols[0]
            if dt_cols:
                dt_col = dt_cols[0]
                df_area = pd.DataFrame({
                    'Date': pd.to_datetime(frame[dt_col], errors='coerce', utc=True),
                    'Value': pd.to_numeric(frame[num_col], errors='coerce')
                }).dropna()
                if not df_area.empty:
                    df_area = df_area.sort_values('Date')
                    df_area['Date'] = df_area['Date'].dt.floor('D')
                    area_agg = df_area.groupby('Date', as_index=False)['Value'].mean()
                    fig_area = px.area(area_agg, x='Date', y='Value', title=f'Area Trend ({num_col})')
                    figs['area'] = base_layout(fig_area)
            else:
                df_area = sample_features[[num_col]].copy()
                df_area['Index'] = np.arange(len(df_area))
                fig_area = px.area(df_area, x='Index', y=num_col, title=f'Area Trend ({num_col})')
                figs['area'] = base_layout(fig_area)
    except Exception:
        pass

    # 15. Line Chart
    try:
        if numeric_cols:
            num_col = numeric_cols[0]
            if dt_cols:
                dt_col = dt_cols[0]
                df_line = pd.DataFrame({
                    'Date': pd.to_datetime(frame[dt_col], errors='coerce', utc=True),
                    'Value': pd.to_numeric(frame[num_col], errors='coerce')
                }).dropna()
                if not df_line.empty:
                    df_line = df_line.sort_values('Date')
                    df_line['Date'] = df_line['Date'].dt.floor('D')
                    line_agg = df_line.groupby('Date', as_index=False)['Value'].mean()
                    fig_line = px.line(line_agg, x='Date', y='Value', title=f'Line Trend ({num_col})')
                    figs['line'] = base_layout(fig_line)
            else:
                df_line = sample_features[[num_col]].copy()
                df_line['Index'] = np.arange(len(df_line))
                fig_line = px.line(df_line, x='Index', y=num_col, title=f'Line Trend ({num_col})')
                figs['line'] = base_layout(fig_line)
    except Exception:
        pass

    # 16. Line 3D
    try:
        top_num = features.var(numeric_only=True).sort_values(ascending=False).head(3).index.tolist()
        if len(top_num) >= 3:
            df_line3d = sample_features[top_num].copy()
            df_line3d['Step'] = np.arange(len(df_line3d))
            df_line3d = df_line3d.sort_values('Step')
            fig_line3d = px.line_3d(df_line3d, x=top_num[0], y=top_num[1], z=top_num[2], title='Line 3D (Top 3 Features)')
            figs['line_3d'] = base_layout(fig_line3d, 500)
    except Exception:
        pass

    # 17. Histogram 2D
    try:
        top_num = features.var(numeric_only=True).sort_values(ascending=False).head(2).index.tolist()
        if len(top_num) >= 2:
            df_h2d = sample_features[top_num].copy()
            fig_hist2d = go.Figure(data=go.Histogram2d(x=df_h2d[top_num[0]], y=df_h2d[top_num[1]], colorscale='Blues'))
            fig_hist2d.update_layout(title=f'Histogram2d ({top_num[0]} vs {top_num[1]})', xaxis_title=top_num[0], yaxis_title=top_num[1])
            figs['histogram2d'] = base_layout(fig_hist2d, 450)
    except Exception:
        pass

    # 18. Density Heatmap
    try:
        top_num = features.var(numeric_only=True).sort_values(ascending=False).head(2).index.tolist()
        if len(top_num) >= 2:
            df_dh = sample_features[top_num].copy()
            fig_dh = px.density_heatmap(df_dh, x=top_num[0], y=top_num[1], title=f'Density Heatmap ({top_num[0]} vs {top_num[1]})', color_continuous_scale='Viridis')
            figs['density_heatmap'] = base_layout(fig_dh, 450)
    except Exception:
        pass

    # 19. Heatmap (Categorical Cross-Tab)
    try:
        if len(cat_cols) >= 2:
            c1, c2 = cat_cols[0], cat_cols[1]
            top1 = _top_categories(frame[c1], 8).index
            top2 = _top_categories(frame[c2], 8).index
            heat_df = frame[frame[c1].isin(top1) & frame[c2].isin(top2)]
            if not heat_df.empty:
                pivot = pd.crosstab(heat_df[c1], heat_df[c2])
                fig_heat = px.imshow(pivot, title=f'Heatmap: {c1} vs {c2}', color_continuous_scale='YlOrRd')
                figs['categorical_heatmap'] = base_layout(fig_heat, 450)
    except Exception:
        pass

    # 20. Strip Plot
    try:
        if numeric_cols and cat_cols:
            num_col = numeric_cols[0]
            cat_col = cat_cols[0]
            top_cats = _top_categories(frame[cat_col], 8).index
            df_strip = sample_frame[[cat_col, num_col]].copy()
            df_strip = df_strip[df_strip[cat_col].isin(top_cats)]
            df_strip[num_col] = pd.to_numeric(df_strip[num_col], errors='coerce')
            df_strip = df_strip.dropna()
            if not df_strip.empty:
                fig_strip = px.strip(df_strip, x=cat_col, y=num_col, color=cat_col, title=f'Strip Plot ({num_col} by {cat_col})', color_discrete_sequence=color_seq)
                figs['strip'] = base_layout(fig_strip)
    except Exception:
        pass

    # 21. Funnel
    try:
        if cat_cols:
            cat_col = cat_cols[0]
            counts = _top_categories(frame[cat_col], 8)
            df_funnel = counts.reset_index()
            df_funnel.columns = [cat_col, 'Count']
            fig_funnel = px.funnel(df_funnel, x='Count', y=cat_col, title=f'Funnel: {cat_col}')
            figs['funnel'] = base_layout(fig_funnel)
    except Exception:
        pass

    # 22. Sunburst
    try:
        path_cols, cat_df = _build_categorical_frame(min_cols=2)
        if path_cols:
            df_sun = cat_df.copy()
            if fallback_num_col and fallback_num_col in features.columns:
                df_sun['Value'] = pd.to_numeric(features[fallback_num_col], errors='coerce').values
                df_sun = df_sun.dropna(subset=path_cols + ['Value'])
                if not df_sun.empty:
                    fig_sun = px.sunburst(df_sun, path=path_cols[:3], values='Value', title='Sunburst')
                    figs['sunburst'] = base_layout(fig_sun, 500)
            else:
                df_sun['Value'] = 1
                fig_sun = px.sunburst(df_sun, path=path_cols[:3], values='Value', title='Sunburst')
                figs['sunburst'] = base_layout(fig_sun, 500)
    except Exception:
        pass

    # 23. Treemap
    try:
        path_cols, cat_df = _build_categorical_frame(min_cols=1)
        if path_cols:
            df_tree = cat_df.copy()
            if fallback_num_col and fallback_num_col in features.columns:
                df_tree['Value'] = pd.to_numeric(features[fallback_num_col], errors='coerce').values
                df_tree = df_tree.dropna(subset=path_cols + ['Value'])
                if not df_tree.empty:
                    fig_tree = px.treemap(df_tree, path=path_cols[:2], values='Value', title='Treemap')
                    figs['treemap'] = base_layout(fig_tree, 500)
            else:
                df_tree['Value'] = 1
                fig_tree = px.treemap(df_tree, path=path_cols[:2], values='Value', title='Treemap')
                figs['treemap'] = base_layout(fig_tree, 500)
    except Exception:
        pass

    # 24. Timeline
    try:
        timeline_df = None
        timeline_source = sample_frame
        if len(dt_cols) >= 2:
            start_col, end_col = dt_cols[0], dt_cols[1]
            timeline_df = pd.DataFrame({
                'Start': pd.to_datetime(timeline_source[start_col], errors='coerce', utc=True),
                'End': pd.to_datetime(timeline_source[end_col], errors='coerce', utc=True)
            }, index=timeline_source.index)
        elif dt_cols:
            start_col = dt_cols[0]
            dur_col = next((c for c in fallback_numeric_cols if any(k in c.lower() for k in ['duration', 'days', 'hours'])), None)
            if dur_col and dur_col in features.columns:
                duration = pd.to_numeric(features[dur_col].loc[timeline_source.index], errors='coerce')
                timeline_df = pd.DataFrame({
                    'Start': pd.to_datetime(timeline_source[start_col], errors='coerce', utc=True),
                    'Duration': duration
                }, index=timeline_source.index)
                timeline_df['End'] = timeline_df['Start'] + pd.to_timedelta(timeline_df['Duration'].fillna(0), unit='D')
        if timeline_df is not None:
            timeline_df = timeline_df.dropna(subset=['Start', 'End']).copy()
            if timeline_df.empty:
                timeline_df = None
        if timeline_df is None:
            n_rows = len(timeline_source)
            if n_rows > 0:
                base = pd.Timestamp('2020-01-01', tz='UTC')
                starts = base + pd.to_timedelta(np.arange(n_rows), unit='D')
                if fallback_num_col and fallback_num_col in features.columns:
                    raw = pd.to_numeric(features[fallback_num_col].loc[timeline_source.index], errors='coerce')
                    raw = raw.fillna(raw.median() if raw.notna().any() else 1).abs()
                    if raw.max() != raw.min():
                        scaled = (raw - raw.min()) / (raw.max() - raw.min())
                        durations = scaled * 9 + 1
                    else:
                        durations = pd.Series([1] * n_rows, index=timeline_source.index)
                else:
                    durations = pd.Series([1] * n_rows, index=timeline_source.index)
                timeline_df = pd.DataFrame({
                    'Start': starts,
                    'End': starts + pd.to_timedelta(durations, unit='D')
                }, index=timeline_source.index)
        if timeline_df is not None:
            timeline_df = timeline_df.dropna(subset=['Start', 'End']).copy()
            if not timeline_df.empty:
                if cat_cols:
                    timeline_df['Label'] = timeline_source.loc[timeline_df.index, cat_cols[0]].astype(str).values
                elif labels is not None and labels.nunique() > 1:
                    timeline_df['Label'] = sample_labels.loc[timeline_df.index].astype(str).values
                else:
                    timeline_df['Label'] = [f'Item {i+1}' for i in range(len(timeline_df))]
                timeline_df = timeline_df.iloc[:200]
                fig_tl = px.timeline(timeline_df, x_start='Start', x_end='End', y='Label', title='Timeline')
                figs['timeline'] = base_layout(fig_tl, 450)
    except Exception:
        pass

    # 25. Waterfall
    try:
        if fallback_num_col and fallback_num_col in features.columns:
            num_series = pd.to_numeric(features[fallback_num_col], errors='coerce')
            if cat_cols:
                cat_series = frame[cat_cols[0]].astype(str)
                df_wf = pd.DataFrame({'Category': cat_series, 'Value': num_series})
                df_wf = df_wf.dropna()
                if not df_wf.empty:
                    agg = df_wf.groupby('Category')['Value'].sum().sort_values(ascending=False).head(8)
                    wf_df = agg.reset_index()
                    wf_df.columns = ['Category', 'Delta']
                    fig_wf = go.Figure(go.Waterfall(x=wf_df['Category'], y=wf_df['Delta']))
                    fig_wf.update_layout(title='Waterfall by Category')
                    figs['waterfall'] = base_layout(fig_wf, 450)
            else:
                df_wf = pd.DataFrame({'Category': _bin_series(num_series), 'Value': num_series}).dropna()
                if not df_wf.empty:
                    agg = df_wf.groupby('Category')['Value'].sum().sort_values(ascending=False).head(8)
                    wf_df = agg.reset_index()
                    wf_df.columns = ['Category', 'Delta']
                    fig_wf = go.Figure(go.Waterfall(x=wf_df['Category'], y=wf_df['Delta']))
                    fig_wf.update_layout(title='Waterfall by Binned Value')
                    figs['waterfall'] = base_layout(fig_wf, 450)
                else:
                    ser = num_series.dropna().head(12)
                    if len(ser) >= 3:
                        deltas = ser.diff().fillna(ser.iloc[0])
                        wf_df = pd.DataFrame({'Step': [f'Step {i+1}' for i in range(len(deltas))], 'Delta': deltas.values})
                        fig_wf = go.Figure(go.Waterfall(x=wf_df['Step'], y=wf_df['Delta']))
                        fig_wf.update_layout(title='Waterfall Changes')
                        figs['waterfall'] = base_layout(fig_wf, 450)
    except Exception:
        pass

    # 26. Indicator (Gauge)
    try:
        missing_pct = float(source_frame.isna().mean().mean() * 100)
        completeness = max(0.0, min(100.0, 100.0 - missing_pct))
        fig_gauge = go.Figure(go.Indicator(
            mode='gauge+number',
            value=completeness,
            title={'text': 'Data Completeness (%)'},
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#0b7285'}}
        ))
        figs['indicator_gauge'] = base_layout(fig_gauge, 350)
    except Exception:
        pass

    # 27. Candlestick
    try:
        if fallback_num_col and fallback_num_col in features.columns:
            df_price = pd.DataFrame({'Price': pd.to_numeric(features[fallback_num_col], errors='coerce')})
            if dt_cols:
                df_price['Date'] = pd.to_datetime(frame.loc[df_price.index, dt_cols[0]], errors='coerce', utc=True)
            df_price = df_price.dropna(subset=['Price'])
            if 'Date' in df_price.columns:
                df_price = df_price.dropna(subset=['Date']).sort_values('Date')
            if len(df_price) >= 2:
                window = max(3, min(20, max(1, len(df_price) // 20)))
                idx = np.arange(len(df_price))
                grp = idx // window
                open_ = df_price['Price'].groupby(grp).first()
                high = df_price['Price'].groupby(grp).max()
                low = df_price['Price'].groupby(grp).min()
                close = df_price['Price'].groupby(grp).last()
                if 'Date' in df_price.columns:
                    x_vals = df_price['Date'].groupby(grp).first()
                else:
                    x_vals = open_.index
                fig_candle = go.Figure(data=[go.Candlestick(x=x_vals, open=open_, high=high, low=low, close=close)])
                fig_candle.update_layout(title=f'Candlestick (Derived from {fallback_num_col})')
                figs['candlestick'] = base_layout(fig_candle, 450)
    except Exception:
        pass

    # 28. Choropleth
    try:
        loc_col, loc_mode = _find_location_col(cat_cols)
        if loc_col:
            if numeric_cols:
                val_col = numeric_cols[0]
                df_loc = frame[[loc_col, val_col]].copy()
                df_loc[val_col] = pd.to_numeric(df_loc[val_col], errors='coerce')
                agg = df_loc.groupby(loc_col)[val_col].mean().reset_index()
                agg.columns = [loc_col, 'Value']
            else:
                agg = frame[loc_col].value_counts().reset_index()
                agg.columns = [loc_col, 'Value']
            if not agg.empty:
                fig_choro = px.choropleth(agg, locations=loc_col, locationmode=loc_mode, color='Value', title='Choropleth')
                if loc_mode == 'USA-states':
                    fig_choro.update_geos(scope='usa')
                figs['choropleth'] = base_layout(fig_choro, 500)
    except Exception:
        pass

    # 29. Scatter Geo / Line Geo / Mapbox
    try:
        lat_col, lon_col = _find_lat_lon_cols(frame.columns)
        if lat_col and lon_col:
            geo_df = sample_frame[[lat_col, lon_col]].copy()
            geo_df[lat_col] = pd.to_numeric(geo_df[lat_col], errors='coerce')
            geo_df[lon_col] = pd.to_numeric(geo_df[lon_col], errors='coerce')
            geo_df['Label'] = sample_labels.values
            geo_df = geo_df.dropna()
            if not geo_df.empty:
                fig_geo = px.scatter_geo(geo_df, lat=lat_col, lon=lon_col, color='Label', title='Scatter Geo', color_discrete_sequence=color_seq)
                figs['scatter_geo'] = base_layout(fig_geo, 500)

                if dt_cols:
                    geo_df['Date'] = pd.to_datetime(sample_frame[dt_cols[0]], errors='coerce', utc=True)
                    geo_df = geo_df.dropna(subset=['Date']).sort_values('Date')
                fig_line_geo = px.line_geo(geo_df, lat=lat_col, lon=lon_col, title='Line Geo')
                figs['line_geo'] = base_layout(fig_line_geo, 500)

                fig_map = px.scatter_mapbox(geo_df, lat=lat_col, lon=lon_col, color='Label', title='Scatter Mapbox', mapbox_style='open-street-map', zoom=1)
                figs['scatter_mapbox'] = base_layout(fig_map, 500)

                fig_dmap = px.density_mapbox(geo_df, lat=lat_col, lon=lon_col, radius=12, title='Density Mapbox', mapbox_style='open-street-map', zoom=1)
                figs['density_mapbox'] = base_layout(fig_dmap, 500)
    except Exception:
        pass

    # 30. Scatter Ternary
    try:
        top_num = features.var(numeric_only=True).sort_values(ascending=False).head(3).index.tolist()
        if len(top_num) >= 3:
            df_tern = sample_features[top_num].copy()
            df_tern = df_tern - df_tern.min()
            df_tern = df_tern + 1e-9
            total = df_tern.sum(axis=1)
            df_tern = df_tern.div(total, axis=0)
            df_tern['Label'] = sample_labels.values
            fig_tern = px.scatter_ternary(df_tern, a=top_num[0], b=top_num[1], c=top_num[2], color='Label', title='Scatter Ternary', color_discrete_sequence=color_seq)
            figs['scatter_ternary'] = base_layout(fig_tern, 500)
    except Exception:
        pass
    # ANIMATED GRAPHS
    
    # 31. Animated Scatter (if datetime present)
    try:
        if dt_cols and numeric_cols and len(sample_idx) > 1:
            dt_col = dt_cols[0]
            num_col = numeric_cols[0]
            cat_col = cat_cols[0] if cat_cols else None
            
            df_anim = sample_frame.iloc[sample_idx][[dt_col, num_col]].copy()
            if cat_col:
                df_anim[cat_col] = sample_frame.iloc[sample_idx][cat_col].values
            else:
                df_anim['Group'] = labels.iloc[sample_idx].values
                cat_col = 'Group'
            
            df_anim[dt_col] = pd.to_datetime(df_anim[dt_col], errors='coerce', utc=True)
            df_anim[num_col] = pd.to_numeric(df_anim[num_col], errors='coerce')
            df_anim = df_anim.dropna()
            
            if not df_anim.empty and len(df_anim[dt_col].unique()) > 1:
                df_anim['Date_Str'] = df_anim[dt_col].dt.strftime('%Y-%m-%d')
                fig_anim_scatter = px.scatter(
                    df_anim, x=dt_col, y=num_col, color=cat_col,
                    animation_frame='Date_Str',
                    animation_group=cat_col,
                    size_max=60,
                    range_y=[df_anim[num_col].min() - 5, df_anim[num_col].max() + 5],
                    title='Animated Scatter (Over Time)',
                    color_discrete_sequence=color_seq
                )
                fig_anim_scatter.update_layout(height=500)
                figs['animated_scatter'] = fig_anim_scatter
    except Exception:
        pass

    # 32. Animated Bar Chart (Category Over Time)
    try:
        if dt_cols and cat_cols:
            dt_col = dt_cols[0]
            cat_col = cat_cols[0]
            
            df_bar = sample_frame.iloc[sample_idx][[dt_col, cat_col]].copy()
            df_bar[dt_col] = pd.to_datetime(df_bar[dt_col], errors='coerce', utc=True)
            df_bar['Date_Str'] = df_bar[dt_col].dt.strftime('%Y-%m-%d')
            df_bar = df_bar.dropna()
            
            if not df_bar.empty:
                agg = df_bar.groupby(['Date_Str', cat_col]).size().reset_index(name='Count')
                if len(agg) > 0:
                    fig_anim_bar = px.bar(
                        agg, x=cat_col, y='Count', color=cat_col,
                        animation_frame='Date_Str',
                        title='Animated Bar Chart (Over Time)',
                        color_discrete_sequence=color_seq
                    )
                    fig_anim_bar.update_layout(height=450)
                    figs['animated_bar'] = fig_anim_bar
    except Exception:
        pass

    # 33. Animated Line (Time Series)
    try:
        if dt_cols and numeric_cols:
            dt_col = dt_cols[0]
            num_col = numeric_cols[0]
            if len(cat_cols) > 0:
                cat_col = cat_cols[0]
            else:
                cat_col = None
            
            df_line_anim = sample_frame.iloc[sample_idx][[dt_col, num_col]].copy()
            if cat_col:
                df_line_anim[cat_col] = sample_frame.iloc[sample_idx][cat_col].values
            else:
                df_line_anim['Group'] = labels.iloc[sample_idx].values
                cat_col = 'Group'
            
            df_line_anim[dt_col] = pd.to_datetime(df_line_anim[dt_col], errors='coerce', utc=True)
            df_line_anim[num_col] = pd.to_numeric(df_line_anim[num_col], errors='coerce')
            df_line_anim = df_line_anim.dropna().sort_values(dt_col)
            
            if not df_line_anim.empty and len(df_line_anim) > 2:
                df_line_anim['Step'] = np.arange(len(df_line_anim))
                fig_anim_line = px.line(
                    df_line_anim, x='Step', y=num_col, color=cat_col,
                    title=f'Animated Time Series ({num_col})',
                    color_discrete_sequence=color_seq
                )
                fig_anim_line.update_layout(height=450)
                figs['animated_line'] = fig_anim_line
    except Exception:
        pass


    filter_columns = []
    if selected_label:
        filter_columns.append(selected_label)
    filter_columns += groups.categorical
    filter_columns += groups.datetime
    filter_columns = list(dict.fromkeys(filter_columns))

    filter_values = {}
    for col in filter_columns:
        try:
            values = source_frame[col].astype(str).value_counts().head(50).index.tolist()
        except Exception:
            values = []
        filter_values[col] = values

    sort_columns = []
    if selected_label:
        sort_columns.append(selected_label)
    sort_columns += frame.columns.tolist()

    dataset_options = []
    source_path = ""
    try:
        base_dir = output.resolve().parent.parent
        data_dir = base_dir / "data"
        if data_dir.exists():
            for path in sorted(data_dir.glob("*.csv")):
                dataset_options.append(path.relative_to(base_dir).as_posix())
            uploads_dir = data_dir / "uploads"
            if uploads_dir.exists():
                for path in sorted(uploads_dir.glob("*.csv")):
                    dataset_options.append(path.relative_to(base_dir).as_posix())
        if input_csv is not None:
            try:
                source_path = input_csv.resolve().relative_to(base_dir).as_posix()
            except Exception:
                source_path = input_csv.name
            if source_path and source_path not in dataset_options:
                dataset_options.insert(0, source_path)
    except Exception:
        dataset_options = []
        source_path = input_csv.name if input_csv else ""

    # Auto insights
    insights_html = generate_auto_insights(features, frame, groups, labels)

    meta_info = {
        "dataset_name": input_csv.name if input_csv else "synthetic",
        "n_labels": len(pd.unique(labels)) if labels is not None else 0,
        "n_rows": len(frame),
        "n_features": len(frame.columns),
        "filter_columns": filter_columns,
        "filter_values": filter_values,
        "sort_columns": sort_columns,
        "filter_column": filter_column or "",
        "filter_value": filter_value or "",
        "sort_column": sort_column or "",
        "sort_direction": sort_direction or "asc",
        "dataset_options": dataset_options,
        "source_path": source_path,
        "projection": projection,
    }

    html = build_dashboard_html(figs, insights_html, meta_info, source_frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    return output


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=None)
    p.add_argument('--output', type=Path, default=Path('web/dashboard.html'))
    p.add_argument('--projection', choices=['tsne','umap'], default='tsne')
    p.add_argument('--max-rows', type=int, default=5000)
    p.add_argument('--random-state', type=int, default=42)
    p.add_argument('--filter-col', type=str, default=None)
    p.add_argument('--filter-val', type=str, default=None)
    p.add_argument('--sort-col', type=str, default=None)
    p.add_argument('--sort-dir', type=str, choices=['asc','desc'], default='asc')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    generate_dashboard(
        input_csv=args.input,
        label_col=None,
        max_rows=args.max_rows,
        random_state=args.random_state,
        projection=args.projection,
        umap_neighbors=15,
        umap_min_dist=0.1,
        output=args.output,
        filter_column=args.filter_col,
        filter_value=args.filter_val,
        sort_column=args.sort_col,
        sort_direction=args.sort_dir,
    )
