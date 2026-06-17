# High-Dimensional Data Visualization (Web-Based)

This project builds an interactive web dashboard for large/high-dimensional datasets using only:
- NumPy
- Pandas
- scikit-learn
- Plotly

The dashboard is generated as an HTML file, so you can open it in any browser.

## Features

- Auto-load your CSV dataset (or use built-in sklearn digits dataset)
- Numeric feature cleaning and scaling
- PCA (2D and 3D) interactive projections
- Selectable t-SNE or UMAP 2D projection (sampled for speed on large datasets)
- Explained variance chart
- Correlation heatmap for top-variance features
- KMeans clustering view with silhouette score
- IsolationForest outlier map on PCA plane
- Parallel coordinates explorer for top-variance features
- Automatic column classification into numeric, categorical, and datetime types
- Per-column chart bundles by type:
  - Numeric: histogram, line chart, box plot, bar summary
  - Categorical: bar chart and pie chart
  - Datetime: daily line trend and monthly bar trend
- Responsive UI with modern styling and animations
- Sqlite logging for each processed CSV from the web app

## Project Structure

```text
Visualization/
  README.md
  requirements.txt
  .gitignore
  src/
    generate_dashboard.py
  web/
    .gitkeep
```

## Setup

1. Create a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

### Option A: Use built-in high-dimensional sample dataset

```powershell
python src/generate_dashboard.py
```

This creates:
- `web/dashboard.html`

### Option B: Use your own CSV file

```powershell
python src/generate_dashboard.py --input data/your_dataset.csv --label-col target --max-rows 20000 --output web/my_dashboard.html
```

Choose projection method:

```powershell
python src/generate_dashboard.py --input data/your_dataset.csv --label-col target --projection tsne --output web/tsne_dashboard.html
python src/generate_dashboard.py --input data/your_dataset.csv --label-col target --projection umap --umap-neighbors 15 --umap-min-dist 0.1 --output web/umap_dashboard.html
```

### Option C: Import CSV directly from Kaggle

```powershell
python src/generate_dashboard.py --kaggle-dataset uciml/iris --kaggle-csv Iris.csv --label-col Species --output web/kaggle_dashboard.html
```

Notes:
- `--kaggle-dataset` format is `owner/dataset`
- `--kaggle-csv` is optional; if not provided, the largest CSV in that dataset is selected
- Downloaded CSV is copied into `data/`

Arguments:
- `--input`: path to CSV dataset
- `--label-col`: optional class/label column for color grouping
- `--max-rows`: optional row cap for performance (default 15000)
- `--output`: output HTML path (default `web/dashboard.html`)
- `--random-state`: random seed (default 42)
- `--kaggle-dataset`: Kaggle dataset reference, ex: `uciml/iris`
- `--kaggle-csv`: target CSV file name inside Kaggle dataset
- `--projection`: choose `tsne` or `umap` for the nonlinear manifold plot
- `--umap-neighbors`: UMAP neighborhood size (default 15)
- `--umap-min-dist`: UMAP minimum distance (default 0.1)

## Web App (Upload CSV + Choose t-SNE/UMAP)

Run the web app:

```powershell
python src/web_app.py --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

In the form you can:
- Upload a CSV file
- Select projection (`tsne` or `umap`)
- Generate and open interactive dashboard directly in browser

## Bulk Dataset (Millions Of Rows)

Use the included downloader to fetch a public large-scale dataset:

- Dataset: HIGGS (UCI)
- Size: 11,000,000 rows and 29 columns
- Source: https://archive.ics.uci.edu/ml/datasets/HIGGS

Download compressed dataset (`HIGGS.csv.gz`):

```powershell
python src/get_bulk_dataset.py
```

Download and also create a dashboard-friendly preview CSV:

```powershell
python src/get_bulk_dataset.py --preview-rows 1000000
```

Optional (very large): extract full CSV:

```powershell
python src/get_bulk_dataset.py --extract
```

CSV handling in web app:
- You only need to upload CSV and choose method.
- Mixed-type columns (text/category/date/number) are auto-converted to numeric features.
- If common label columns are present (`label`, `target`, `class`, `category`, `species`, `y`), they are auto-used for coloring.
- The generated HTML now includes category-wise chart sections for each detected column type.

MongoDB logging (optional):
- The web app stores one document per generated dashboard run.
- If MongoDB is unavailable, dashboard generation still works and logging is skipped.

Set environment variables before running `src/web_app.py`:

Each logged document includes:
- Uploaded CSV path/name
- Generated HTML path/name
- Requested projection type
- Row and column count
- Detected numeric/categorical/datetime column lists

## Notes For Large Datasets

- t-SNE is computationally expensive; this project automatically samples up to 2000 rows for t-SNE.
- PCA plots still use all loaded rows.
- If dataset is very large, reduce `--max-rows` for faster processing.

## Next Improvements (Optional)

- Add clustering views (KMeans/DBSCAN) with color-coded results
- Add feature-selection controls in the generated page
- Add an upload UI using a lightweight web framework later if needed
