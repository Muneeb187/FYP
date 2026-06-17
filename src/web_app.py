from __future__ import annotations

import argparse
import difflib
import json
import os
import re
# import pysqlite3 as sqlite3
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Optional
from flask import Flask, redirect, render_template, request, send_file, url_for, session
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

try:
  from dotenv import load_dotenv
except Exception:
  load_dotenv = None

try:
  from .generate_dashboard import generate_dashboard
  from .utils import infer_column_groups, read_csv_with_fallback, is_medical_dataset
except ImportError:
  from generate_dashboard import generate_dashboard
  from utils import infer_column_groups, read_csv_with_fallback, is_medical_dataset

try:
  from .compare import generate_comparisons
except ImportError:
  from compare import generate_comparisons

try:
  from .dataset_insights import build_dataset_profile, profile_to_dict
  from .dataset_recommender import recommend_datasets_for_dataframe, recommend_visualizations
except ImportError:
  from dataset_insights import build_dataset_profile, profile_to_dict
  from dataset_recommender import recommend_datasets_for_dataframe, recommend_visualizations



BASE_DIR = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
  load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-secret-change")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
OUTPUT_DIR = BASE_DIR / "web"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = BASE_DIR / "data" / "app.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def init_db():
  """Initialize SQLite database with users table."""
  try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
      CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT DEFAULT 'user',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      )
    """)
    conn.commit()
    conn.close()
  except Exception:
    pass


init_db()


def get_user(username: str) -> Optional[dict]:
  """Get user from SQLite database."""
  try:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, password, role FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    if row:
      return dict(row)
    return None
  except Exception:
    return None


def create_user(username: str, password_hash: str, role: str = "user") -> bool:
  """Create user in SQLite database."""
  try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute(
      "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
      (username, password_hash, role)
    )
    conn.commit()
    conn.close()
    return True
  except Exception:
    return False



def admin_exists() -> bool:
  """Check if any admin user exists in the database."""
  try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'")
    count = cursor.fetchone()[0]
    conn.close()
    return count > 0
  except Exception:
    return False




def resolve_source_path(source: str) -> Optional[Path]:
  if not source:
    return None
  try:
    base = BASE_DIR.resolve()
    candidate = (base / source).resolve()
    if not candidate.exists() or candidate.suffix.lower() != ".csv":
      return None
    data_dir = (base / "data").resolve()
    uploads_dir = (data_dir / "uploads").resolve()
    if str(candidate).startswith(str(data_dir)) or str(candidate).startswith(str(uploads_dir)):
      return candidate
  except Exception:
    return None
  return None


def _format_bytes(size: int) -> str:
  if size < 1024:
    return f"{size} B"
  size_value = float(size)
  for unit in ("KB", "MB", "GB", "TB"):
    size_value /= 1024.0
    if size_value < 1024:
      return f"{size_value:.1f} {unit}"
  return f"{size_value:.1f} PB"


def _format_timestamp(ts: float) -> str:
  try:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
  except Exception:
    return "-"


def _resolve_admin_file(name: str, root: Path, suffix: str) -> Optional[Path]:
  if not name:
    return None
  safe_name = Path(name).name
  if suffix and not safe_name.lower().endswith(suffix):
    return None
  root_resolved = root.resolve()
  candidate = (root_resolved / safe_name).resolve()
  if root_resolved not in candidate.parents:
    return None
  if not candidate.exists() or not candidate.is_file():
    return None
  return candidate


def _check_login(role: Optional[str] = None, login_url: Optional[str] = None):
  user = session.get("user")
  user_role = session.get("role")

  if not user:
    if login_url:
      return redirect(login_url)
    return redirect(url_for("user_login", next=request.path))

  # Logged in but wrong role
  if role and user_role != role:
    if user_role == 'admin':
      return redirect(url_for('admin_dashboard', next=request.path))
    return ("Forbidden", 403)

  return None



def _require_login(role: Optional[str] = None):
  def decorator(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
      login_url = url_for("admin_login", next=request.path) if role == 'admin' else None
      auth_response = _check_login(role, login_url)
      if auth_response is not None:
        return auth_response
      return fn(*args, **kwargs)
    return wrapper
  return decorator


def get_db_status() -> tuple[bool, str]:
  try:
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users")
    conn.close()
    return True, "SQLite database connected."
  except Exception as exc:
    return False, f"SQLite error: {exc}"
CHAT_SYSTEM_PROMPT = (
  "You are a highly intelligent, friendly, and conversational human-like AI mentor. "
  "Your goal is to answer ANY type of logical, conceptual, scientific, or general questions the user has. "
  "While you are integrated into a data dashboard, you are not restricted to data topics. "
  "Feel free to explain complex ideas using relatable analogies. Be conversational, empathetic, and robust in your reasoning."
)


def _call_chat_api(message: str) -> Optional[str]:
  gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
  openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()

  if gemini_api_key:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_api_key}"
    payload = {
      "contents": [{"parts": [{"text": f"{CHAT_SYSTEM_PROMPT}\n\nUser: {message}"}]}]
    }
    req = urllib.request.Request(
      url,
      data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    try:
      with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        if candidates:
          content = candidates[0].get("content", {}).get("parts", [])[0].get("text")
          if content:
            return content.strip()
    except Exception as e:
      print(f"Gemini API Error: {e}")

  if openai_api_key:
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    payload = {
      "model": model,
      "messages": [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": message},
      ],
      "temperature": 0.6,
      "max_tokens": 2000,
    }

    req = urllib.request.Request(
      f"{base_url}/chat/completions",
      data=json.dumps(payload).encode("utf-8"),
      headers={
        "Authorization": f"Bearer {openai_api_key}",
        "Content-Type": "application/json",
      },
      method="POST",
    )

    try:
      with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
      choices = data.get("choices", [])
      if choices:
        content = choices[0].get("message", {}).get("content")
        if content:
          return content.strip()
    except Exception as e:
      print(f"OpenAI API Error: {e}")

  return None


def _normalize_text(value: str) -> str:
  cleaned = re.sub(r"[^a-z0-9]+", " ", (value or "").lower())
  return re.sub(r"\s+", " ", cleaned).strip()


def _fuzzy_match(text: str, keywords: list[str]) -> bool:
  if not text:
    return False
  text_norm = _normalize_text(text)
  if not text_norm:
    return False
  tokens = text_norm.split()
  for keyword in keywords:
    key_norm = _normalize_text(keyword)
    if not key_norm:
      continue
    if key_norm in text_norm:
      return True
    if difflib.SequenceMatcher(None, key_norm, text_norm).ratio() >= 0.78:
      return True
    for token in tokens:
      if difflib.SequenceMatcher(None, key_norm, token).ratio() >= 0.84:
        return True
  return False


def _build_faq_reply(message: str) -> str:
  text = message or ""

  topics = [
    {
      "name": "pca",
      "keywords": ["pca", "pca2d", "pca 2d", "principal component", "principal components"],
      "reply": (
        "PCA 2D reduces many numeric columns down to two principal components. "
        "Example: with age, blood pressure, and weight, PCA creates two new axes that keep the most variance, "
        "so points that were similar stay close in the 2D plot."
      ),
    },
    {
      "name": "tsne",
      "keywords": ["tsne", "t-sne", "t sne"],
      "reply": (
        "t-SNE is a nonlinear method that keeps nearby points close in 2D. "
        "Example: if two patients have very similar lab results, t-SNE places them near each other, "
        "even if the global distances are distorted."
      ),
    },
    {
      "name": "umap",
      "keywords": ["umap"],
      "reply": (
        "UMAP is a fast nonlinear projection that preserves local structure and some global structure. "
        "Example: clusters of similar rows often stay grouped, and distances are more stable than t-SNE."
      ),
    },
    {
      "name": "outliers",
      "keywords": ["outlier", "outliers", "anomaly"],
      "reply": (
        "Outlier plots show extreme values outside the typical range. "
        "Example: if most heart rates are 60-100, a 160 value will appear as an outlier in the box plot."
      ),
    },
    {
      "name": "isolation_forest",
      "keywords": ["isolation forest", "isolationforest", "i forest", "iforest"],
      "reply": (
        "Isolation Forest is an anomaly detection method. It randomly splits features and isolates unusual points faster than normal points. "
        "Example: a patient with very unusual temperature and oxygen levels will get isolated early and flagged as an outlier."
      ),
    },
    {
      "name": "waterfall",
      "keywords": ["waterfall", "category count", "category bar"],
      "reply": (
        "Waterfall here is a category count bar chart. "
        "Example: if the column is 'disease', the bars show how many rows belong to each disease."
      ),
    },
    {
      "name": "filter_sort",
      "keywords": ["filter", "filters", "sort", "sorting"],
      "reply": (
        "Filters regenerate the dashboard with only matching rows, and sorting changes the order by a column. "
        "Example: filter gender=male and sort by age to see male rows ordered by age."
      ),
    },
    {
      "name": "compare",
      "keywords": ["compare", "comparison", "difference"],
      "reply": (
        "Use 'Compare two CSVs' to upload two files and view side-by-side charts for matching columns. "
        "Example: compare covid vs influenza datasets to see PCA and outlier differences per feature."
      ),
    },
    {
      "name": "mean",
      "keywords": ["mean", "average", "avg"],
      "reply": (
        "The mean is the average value of a numeric column. "
        "Example: average age is the total of all ages divided by the number of rows."
      ),
    },
    {
      "name": "median",
      "keywords": ["median"],
      "reply": (
        "The median is the middle value after sorting a column. "
        "Example: if ages are 18, 21, 30, the median is 21."
      ),
    },
    {
      "name": "variance",
      "keywords": ["variance", "std", "standard deviation", "std dev"],
      "reply": (
        "Variance and standard deviation show how spread out values are. "
        "Example: a column with values 10, 10, 10 has low spread; 2, 10, 18 has higher spread."
      ),
    },
    {
      "name": "correlation",
      "keywords": ["correlation", "corr"],
      "reply": (
        "Correlation measures how two numeric columns move together. "
        "Example: if study_hours goes up and scores go up, correlation is positive."
      ),
    },
    {
      "name": "scatter",
      "keywords": ["scatter", "scatterplot", "scatter plot"],
      "reply": (
        "A scatter plot shows how two numeric columns relate. "
        "Example: each point is one row with x=age and y=stress_level."
      ),
    },
    {
      "name": "histogram",
      "keywords": ["histogram", "distribution", "hist", "density"],
      "reply": (
        "A histogram shows how values are distributed. "
        "Example: it shows whether ages cluster around 20 or spread across many bins."
      ),
    },
    {
      "name": "boxplot",
      "keywords": ["box", "boxplot", "box plot"],
      "reply": (
        "A box plot summarizes a column with median, quartiles, and outliers. "
        "Example: it highlights unusually high or low values."
      ),
    },
    {
      "name": "bar",
      "keywords": ["bar", "bar chart", "category", "count"],
      "reply": (
        "A bar chart compares counts across categories. "
        "Example: how many rows are in each disease group."
      ),
    },
    {
      "name": "clustering",
      "keywords": ["cluster", "clustering", "kmeans", "k-means"],
      "reply": (
        "Clustering groups similar rows without labels. "
        "Example: k-means can group patients by similar lab patterns into clusters."
      ),
    },
    {
      "name": "classification",
      "keywords": ["classification", "classifier"],
      "reply": (
        "Classification predicts a category label. "
        "Example: predicting disease type from symptoms."
      ),
    },
    {
      "name": "regression",
      "keywords": ["regression", "predict", "prediction"],
      "reply": (
        "Regression predicts a numeric value. "
        "Example: predicting hospital stay length from vitals and age."
      ),
    },
    {
      "name": "scaling",
      "keywords": ["scale", "scaling", "standardize", "normalize", "normalization"],
      "reply": (
        "Scaling puts numeric columns on similar ranges. "
        "Example: standardization makes each column have mean 0 and standard deviation 1."
      ),
    },
    {
      "name": "missing",
      "keywords": ["missing", "null", "nan", "impute", "imputation"],
      "reply": (
        "Missing values are empty entries. You can drop rows or fill with a statistic like mean or median. "
        "Example: replace missing ages with the median age."
      ),
    },
  ]

  for topic in topics:
    if _fuzzy_match(text, topic["keywords"]):
      return topic["reply"]

  return (
    "Hmm, I'm currently running in offline mode without my AI brain connected, so I'm limited right now! "
    "If you connect my API key, I'd be happy to answer any complex, logical, or general questions you have."
  )

@app.route('/admin')
@_require_login(role='admin')
def admin_index():
  return render_template('admin_admin.html', db_status=get_db_status()[1])



@app.route('/admin/signup', methods=['GET', 'POST'])
def admin_signup():
  # Allow initial signup only if no admin exists
  can_create = not admin_exists()

  if request.method == 'POST':
    if not can_create:
      return ("Admin signup disabled", 403)
    username = (request.form.get('username') or '').strip()
    password = request.form.get('password') or ''
    if not username or not password:
      return render_template('admin_signup.html', db_status=get_db_status()[1], error="Missing fields")
    if get_user(username):
      return render_template('admin_signup.html', db_status=get_db_status()[1], error="User already exists")
    hashed = generate_password_hash(password)
    if not create_user(username, hashed, 'admin'):
      return render_template('admin_signup.html', db_status=get_db_status()[1], error="Failed to create user")
    session['user'] = username
    session['role'] = 'admin'
    return redirect(url_for('admin_index'))

  if not can_create:
    db_status = get_db_status()[1]
    return render_template("""
    <div style='font-family:Segoe UI, Tahoma, sans-serif; padding:24px;'>
      <h1>Signup disabled</h1>
      <p>An admin account already exists. Please <a href='/admin/login'>login</a> instead.</p>
      <p style='margin-top: 16px; color:#334155;'>""" + db_status + """</p>
    </div>
    """)

  db_status = get_db_status()[1]
  return render_template('admin_signup.html', db_status=db_status)


@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
  if request.method == 'POST':
    username = (request.form.get('username') or '').strip()
    password = request.form.get('password') or ''
    user = get_user(username)
    if not user or not check_password_hash(user['password'], password):
      return render_template('admin_login.html', db_status=get_db_status()[1], error="Invalid credentials")
    if user.get('role') != 'admin':
      return render_template('admin_login.html', db_status=get_db_status()[1], error="This login is for admins only. Please use the User Login page.")
    session['user'] = username
    session['role'] = 'admin'
    next_url = request.args.get('next') or url_for('admin_index')
    return redirect(next_url)

  return render_template('admin_login.html', db_status=get_db_status()[1])


@app.route('/admin/logout', methods=['POST'])
def admin_logout():
  session.pop('user', None)
  session.pop('role', None)
  return redirect(url_for('admin_login'))


@app.route('/admin/create_user', methods=['POST'])
@_require_login(role='admin')
def admin_create_user():
  username = (request.form.get('username') or '').strip()
  password = request.form.get('password') or ''
  role = request.form.get('role') or 'user'
  if not username or not password:
    return ("Missing fields", 400)
  if get_user(username):
    return ("User exists", 400)
  hashed = generate_password_hash(password)
  if not create_user(username, hashed, role):
    return ("Failed to create user", 500)
  return redirect(url_for('admin_index'))

@app.get("/")
def index():
  # Gate by role:
  # - admin -> /admin
  # - user -> /user
  # - guest -> /user/login
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response

  if session.get('role') == 'admin':
    return redirect(url_for('admin_index'))
  return redirect(url_for('user_dashboard'))



@app.get("/account")
def account_page():
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response
  username = session.get("user")
  role = session.get("role")
  return render_template('account.html', username=username, role=role)


# -------------------------
# User auth + dashboard
# -------------------------

@app.get('/user')
def user_dashboard():
  auth_response = _check_login(role='user', login_url=url_for('user_login', next=request.path))
  if auth_response is not None:
    return auth_response

  # Find latest dashboard
  try:
    latest = sorted(OUTPUT_DIR.glob("webapp_*.html"), key=lambda p: p.stat().st_mtime)
    last_name = latest[-1].name if latest else None
  except Exception:
    last_name = None

  return render_template('user_dashboard.html', error=None,
    dashboard_file=last_name,
  )


@app.route('/user/login', methods=['GET', 'POST'])
def user_login():
  if request.method == 'POST':
    username = (request.form.get('username') or '').strip()
    password = request.form.get('password') or ''
    user = get_user(username)
    if not user or not check_password_hash(user['password'], password):
      return render_template('user_login.html', error="Invalid credentials")
    if user.get('role') != 'user':
      return render_template('user_login.html', error="This account is not a user account.")

    session['user'] = username
    session['role'] = 'user'
    next_url = request.args.get('next') or url_for('user_dashboard')
    return redirect(next_url)

  return render_template('user_login.html', error=None)


@app.route('/user/signup', methods=['GET', 'POST'])
def user_signup():
  if request.method == 'POST':
    username = (request.form.get('username') or '').strip()
    password = request.form.get('password') or ''

    if not username or not password:
      return render_template('user_signup.html', error="Missing fields")
    if get_user(username):
      return render_template('user_signup.html', error="Username already exists")

    hashed = generate_password_hash(password)
    if not create_user(username, hashed, 'user'):
      return render_template('user_signup.html', error="Failed to create user")

    session['user'] = username
    session['role'] = 'user'
    return redirect(url_for('user_dashboard'))

  return render_template('user_signup.html', error=None)


@app.post('/user/logout')
def user_logout():
  session.pop('user', None)
  session.pop('role', None)
  return redirect(url_for('user_login'))



@app.route("/compare", methods=["GET", "POST"])
def compare_view():
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response
  if request.method == "POST":
    file1 = request.files.get("file1")
    file2 = request.files.get("file2")
    if file1 is None or file2 is None or not file1.filename or not file2.filename:
      return render_template('compare.html', error="Please upload two CSV files.",
        results_json=None,
        file1_name="",
        file2_name="",
        label_left_json=json.dumps("Dataset A", ensure_ascii=True),
        label_right_json=json.dumps("Dataset B", ensure_ascii=True),
      )

    filename1 = secure_filename(file1.filename)
    filename2 = secure_filename(file2.filename)
    if not filename1.lower().endswith(".csv") or not filename2.lower().endswith(".csv"):
      return render_template('compare.html', error="Both files must be .csv.",
        results_json=None,
        file1_name=filename1,
        file2_name=filename2,
        label_left_json=json.dumps(filename1 or "Dataset A", ensure_ascii=True),
        label_right_json=json.dumps(filename2 or "Dataset B", ensure_ascii=True),
      )

    stamp = int(time.time())
    upload_path1 = UPLOAD_DIR / f"compare_{stamp}_a_{filename1}"
    upload_path2 = UPLOAD_DIR / f"compare_{stamp}_b_{filename2}"
    file1.save(upload_path1)
    file2.save(upload_path2)

    try:
      df1 = read_csv_with_fallback(upload_path1, low_memory=False)
      df2 = read_csv_with_fallback(upload_path2, low_memory=False)
      
      if not is_medical_dataset(df1) or not is_medical_dataset(df2):
        upload_path1.unlink(missing_ok=True)
        upload_path2.unlink(missing_ok=True)
        return render_template('compare.html', error="Both datasets must be medical datasets (e.g., COVID-19, diseases, clinical data).",
          results_json=None,
          file1_name=filename1,
          file2_name=filename2,
          label_left_json=json.dumps(filename1 or "Dataset A", ensure_ascii=True),
          label_right_json=json.dumps(filename2 or "Dataset B", ensure_ascii=True),
        )

      results = generate_comparisons(df1, df2)
    except Exception as exc:
      return render_template('compare.html', error=f"Comparison failed: {exc}",
        results_json=None,
        file1_name=filename1,
        file2_name=filename2,
        label_left_json=json.dumps(filename1 or "Dataset A", ensure_ascii=True),
        label_right_json=json.dumps(filename2 or "Dataset B", ensure_ascii=True),
      )

    if not results:
      return render_template('compare.html', error="No matching columns were found to compare.",
        results_json=None,
        file1_name=filename1,
        file2_name=filename2,
        label_left_json=json.dumps(filename1 or "Dataset A", ensure_ascii=True),
        label_right_json=json.dumps(filename2 or "Dataset B", ensure_ascii=True),
      )

    return render_template('compare.html', error=None,
      results_json=json.dumps(results, ensure_ascii=True),
      file1_name=filename1,
      file2_name=filename2,
      label_left_json=json.dumps(filename1 or "Dataset A", ensure_ascii=True),
      label_right_json=json.dumps(filename2 or "Dataset B", ensure_ascii=True),
    )

  return render_template('compare.html', error=None,
    results_json=None,
    file1_name="",
    file2_name="",
    label_left_json=json.dumps("Dataset A", ensure_ascii=True),
    label_right_json=json.dumps("Dataset B", ensure_ascii=True),
  )

@app.route("/insights", methods=["GET", "POST"])
def insights_view():
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response

  if request.method == "POST":
    file = request.files.get("csv_file")
    if file is None or not file.filename:
      return render_template('insights.html', error="Please upload a CSV file.", profile_json=None, recommendations_json=None)

    filename = secure_filename(file.filename)
    if not filename.lower().endswith(".csv"):
      return render_template('insights.html', error="File must be a .csv", profile_json=None, recommendations_json=None)

    stamp = int(time.time())
    upload_path = UPLOAD_DIR / f"insights_{stamp}_{filename}"
    file.save(upload_path)

    try:
      df = read_csv_with_fallback(upload_path, low_memory=False)
      
      if not is_medical_dataset(df):
        upload_path.unlink(missing_ok=True)
        return render_template('insights.html', error="Dataset must be a medical dataset (e.g., COVID-19, diseases, clinical data).", profile_json=None, recommendations_json=None, viz_json=None)

      groups = infer_column_groups(df)
      profile = build_dataset_profile(df, groups)
      profile_dict = profile_to_dict(profile)
      recommendations = recommend_datasets_for_dataframe(df, groups, filename)
      viz_recommendations = recommend_visualizations(df, groups)
      
    except Exception as exc:
      return render_template('insights.html', error=f"Failed to generate insights: {exc}", profile_json=None, recommendations_json=None, viz_json=None)

    return render_template('insights.html', error=None, profile_json=json.dumps(profile_dict, ensure_ascii=True), recommendations_json=json.dumps(recommendations, ensure_ascii=True), viz_json=json.dumps(viz_recommendations, ensure_ascii=True))

  return render_template('insights.html', error=None, profile_json=None, recommendations_json=None, viz_json=None)

@app.get("/admin")
def admin_dashboard():
  admin_message = (request.args.get("msg") or "").strip()
  admin_message_kind = (request.args.get("level") or "").strip() or "success"
  dashboards = sorted(
    OUTPUT_DIR.glob("webapp_*.html"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
  )
  uploads = sorted(
    UPLOAD_DIR.glob("*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
  )

  dashboards_total = len(dashboards)
  uploads_total = len(uploads)
  dashboards_size = sum(p.stat().st_size for p in dashboards)
  uploads_size = sum(p.stat().st_size for p in uploads)

  latest_dashboard = dashboards[0] if dashboards else None
  latest_upload = uploads[0] if uploads else None

  stats = [
    {
      "title": "Dashboards",
      "value": dashboards_total,
      "note": f"Total size {_format_bytes(dashboards_size)}",
    },
    {
      "title": "Uploads",
      "value": uploads_total,
      "note": f"Total size {_format_bytes(uploads_size)}",
    },
    {
      "title": "Latest Dashboard",
      "value": latest_dashboard.name if latest_dashboard else "None",
      "note": _format_timestamp(latest_dashboard.stat().st_mtime) if latest_dashboard else "-",
    },
    {
      "title": "Latest Upload",
      "value": latest_upload.name if latest_upload else "None",
      "note": _format_timestamp(latest_upload.stat().st_mtime) if latest_upload else "-",
    },
  ]

  dashboard_rows = []
  for item in dashboards[:8]:
    dashboard_rows.append({
      "name": item.name,
      "modified": _format_timestamp(item.stat().st_mtime),
      "size": _format_bytes(item.stat().st_size),
      "url": url_for("open_dashboard", filename=item.name),
    })

  upload_rows = []
  for item in uploads[:8]:
    upload_rows.append({
      "name": item.name,
      "modified": _format_timestamp(item.stat().st_mtime),
      "size": _format_bytes(item.stat().st_size),
    })

  runs = []
  mongo_status = False

  return render_template('admin.html', admin_message=admin_message,
    admin_message_kind=admin_message_kind,
    stats=stats,
    dashboards=dashboard_rows,
    uploads=upload_rows,
    mongo_status=mongo_status,
    runs=runs,
  )


@app.post("/admin/delete-file")
def admin_delete_file():
  file_type = (request.form.get("type") or "").strip().lower()
  name = (request.form.get("name") or "").strip()
  if file_type == "dashboard":
    target = _resolve_admin_file(name, OUTPUT_DIR, ".html")
    label = "dashboard"
  elif file_type == "upload":
    target = _resolve_admin_file(name, UPLOAD_DIR, ".csv")
    label = "upload"
  else:
    return redirect(url_for("admin_dashboard", msg="Unknown file type.", level="error"))

  if target is None:
    return redirect(url_for("admin_dashboard", msg="File not found.", level="error"))

  try:
    target.unlink()
  except Exception:
    return redirect(url_for("admin_dashboard", msg="Unable to delete file.", level="error"))

  return redirect(url_for("admin_dashboard", msg=f"Deleted {label}: {name}", level="success"))


@app.post("/admin/clear-dashboards")
def admin_clear_dashboards():
  count = 0
  for item in OUTPUT_DIR.glob("webapp_*.html"):
    try:
      item.unlink()
      count += 1
    except Exception:
      continue
  return redirect(url_for("admin_dashboard", msg=f"Deleted {count} dashboards.", level="success"))


@app.post("/admin/clear-uploads")
def admin_clear_uploads():
  count = 0
  for item in UPLOAD_DIR.glob("*.csv"):
    try:
      item.unlink()
      count += 1
    except Exception:
      continue
  return redirect(url_for("admin_dashboard", msg=f"Deleted {count} uploads.", level="success"))



@app.post("/generate")
def generate():
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response
  # Accept both common upload field names to support browser form and API/test clients.
  file = request.files.get("csv_file") or request.files.get("file")
  if file is None or not file.filename:
    return render_template('index.html', error="Please upload a CSV file (field name: 'csv_file' or 'file').",
      dashboard_file=None,
    )

  filename = secure_filename(file.filename)
  if not filename.lower().endswith(".csv"):
    return render_template('index.html', error="Only .csv files are supported.",
      dashboard_file=None,
    )

  upload_path = UPLOAD_DIR / f"{int(time.time())}_{filename}"
  file.save(upload_path)

  projection = (request.form.get("projection") or "tsne").strip().lower()
  if projection not in {"tsne", "umap"}:
    projection = "tsne"

  max_rows = 5000
  random_state = 42
  umap_neighbors = 15
  umap_min_dist = 0.1

  output_name = f"webapp_{projection}_{int(time.time())}.html"
  output_path = OUTPUT_DIR / output_name

  try:
    df_check = read_csv_with_fallback(upload_path, low_memory=False)
    if not is_medical_dataset(df_check):
      upload_path.unlink(missing_ok=True)
      return render_template('index.html', error="Dataset must be a medical dataset (e.g., COVID-19, diseases, clinical data).",
        dashboard_file=None,
      )

    generate_dashboard(
      input_csv=upload_path,
      label_col=None,
      max_rows=max_rows,
      random_state=random_state,
      projection=projection,
      umap_neighbors=umap_neighbors,
      umap_min_dist=umap_min_dist,
      output=output_path,
    )


  except Exception as exc:
    return render_template('index.html', error=str(exc),
      dashboard_file=None,
    )

  return redirect(url_for("open_dashboard", filename=output_name))


@app.get("/regenerate")
def regenerate():
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response
  source = (request.args.get("source") or "").strip()
  source_path = resolve_source_path(source)
  if source_path is None:
    return render_template('index.html', error="Invalid dataset source.",
      dashboard_file=None,
    )

  projection = (request.args.get("projection") or "tsne").strip().lower()
  if projection not in {"tsne", "umap"}:
    projection = "tsne"

  filter_col = request.args.get("filter_col")
  filter_val = request.args.get("filter_val")
  sort_col = request.args.get("sort_col")
  sort_dir = (request.args.get("sort_dir") or "asc").strip().lower()
  if sort_dir not in {"asc", "desc"}:
    sort_dir = "asc"

  max_rows = 5000
  random_state = 42
  umap_neighbors = 15
  umap_min_dist = 0.1

  output_name = f"webapp_{projection}_{int(time.time())}.html"
  output_path = OUTPUT_DIR / output_name

  try:
    generate_dashboard(
      input_csv=source_path,
      label_col=None,
      max_rows=max_rows,
      random_state=random_state,
      projection=projection,
      umap_neighbors=umap_neighbors,
      umap_min_dist=umap_min_dist,
      output=output_path,
      filter_column=filter_col,
      filter_value=filter_val,
      sort_column=sort_col,
      sort_direction=sort_dir,
    )
  except Exception as exc:
    return render_template('index.html', error=f"Unable to apply filter: {exc}",
      dashboard_file=None,
    )

  return redirect(url_for("open_dashboard", filename=output_name))


@app.get("/dashboard/<path:filename>")
def open_dashboard(filename: str):
  auth_response = _check_login()
  if auth_response is not None:
    return auth_response
  try:
    path = OUTPUT_DIR / filename
    if not path.exists() or path.suffix.lower() != ".html":
      return "Dashboard file not found", 404
    return send_file(path)
  except Exception as exc:
    return render_template('index.html', error=f"Unable to open dashboard: {exc}",
      dashboard_file=None,
    )


@app.post("/chat")
def chat():

  auth_response = _check_login()
  if auth_response is not None:
    return auth_response
  payload = request.get_json(silent=True) or {}
  message = str(payload.get("message") or "").strip()
  if not message:
    return {"reply": "Please type a question."}

  if len(message) > 2000:
    message = message[:2000]

  # Always try to answer conceptually from either the LLM (if configured)
  # or from the built-in FAQ-style fallback.
  reply = _call_chat_api(message)
  if not reply:
    reply = _build_faq_reply(message)
  return {"reply": reply}



@app.errorhandler(Exception)
def handle_unexpected_error(exc: Exception):
  return (
    render_template('index.html', error=f"Internal error: {exc}",
      dashboard_file=None,
    ),
    500,
  )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run web CSV uploader for data visualizer")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
