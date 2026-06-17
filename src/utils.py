import pandas as pd

# fallback mapping (VERY IMPORTANT)
COLUMN_MAPPING = {
    "gender": ["sex"],
    "sex": ["gender"],
    "age": ["years"],
    "years": ["age"],
    "stress_level": ["stress", "anxiety_score"],
    "sleep_hours": ["sleep", "sleep_time"]
}


def _normalize_columns(frame: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for col in frame.columns:
        key = str(col).lower()
        if key not in mapping:
            mapping[key] = col
    return mapping


def match_columns(df1, df2):
    matched = []

    cols1_map = _normalize_columns(df1)
    cols2_map = _normalize_columns(df2)
    cols1 = set(cols1_map.keys())
    cols2 = set(cols2_map.keys())
    matched_keys = set()

    # Exact matches
    for key in cols1:
        if key in cols2:
            matched.append((cols1_map[key], cols2_map[key]))
            matched_keys.add(key)

    # Fallback matches
    for key in cols1:
        if key in matched_keys:
            continue
        for alt in COLUMN_MAPPING.get(key, []):
            if alt in cols2:
                matched.append((cols1_map[key], cols2_map[alt]))
                matched_keys.add(key)
                break

    return matched


def get_numeric_columns(df):
    return df.select_dtypes(include=["number"]).columns.tolist()


def get_categorical_columns(df):
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
from dataclasses import dataclass
from typing import cast
from pathlib import Path

@dataclass
class ColumnGroups:
    numeric: list[str]
    categorical: list[str]
    datetime: list[str]
    datetime_parsed: dict[str, pd.Series]

def infer_column_groups(frame: pd.DataFrame) -> ColumnGroups:
    numeric = []
    categorical = []
    datetime_cols = []
    parsed = {}
    n_rows = max(1, len(frame))
    threshold = max(3, int(0.7 * n_rows))
    for col in frame.columns:
        s = frame[col]
        if pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
            continue
        dt = pd.to_datetime(s, errors="coerce", utc=True)
        if dt.notna().sum() >= threshold:
            datetime_cols.append(col)
            parsed[col] = dt
        else:
            categorical.append(col)
    return ColumnGroups(numeric=numeric, categorical=categorical, datetime=datetime_cols, datetime_parsed=parsed)

def read_csv_with_fallback(csv_path: Path, low_memory: bool = False) -> pd.DataFrame:
    encodings = ("utf-8", "cp1252", "latin1")
    last_exc = None
    for enc in encodings:
        try:
            return pd.read_csv(csv_path, low_memory=low_memory, encoding=enc)
        except Exception as exc:
            last_exc = exc
    if last_exc:
        return pd.read_csv(csv_path, low_memory=low_memory)
    return pd.read_csv(csv_path, low_memory=low_memory)


import re

def is_medical_dataset(df: pd.DataFrame) -> bool:
    """
    Checks if a dataset is medical-related by looking for common medical 
    terms in its column names and string values with strict token matching.
    """
    strong_keywords = {
        "patient", "patients", "disease", "diseases", "symptom", "symptoms", 
        "diagnosis", "diagnoses", "treatment", "treatments", "medicine", "medicines", 
        "drug", "drugs", "cholesterol", "glucose", "spo2", "hospital", "hospitals", 
        "clinic", "clinics", "clinical", "medical", "doctor", "doctors", "nurse", 
        "nurses", "surgery", "surgeries", "syndrome", "syndromes", "infection", 
        "infections", "vaccine", "vaccines", "virus", "viruses", "bacteria", 
        "covid", "covid19", "cancer", "cancers", "tumor", "tumors", "diabete", 
        "diabetes", "hypertension", "morbidity", "icu", "pathology", "oncology", 
        "radiology", "cardiology", "neurology", "psychiatry", "pediatrics", 
        "comorbidity", "comorbidities", "prescription", "plasma", "blood", "serum",
        "antigen", "antibody", "antibodies", "vaccination", "outbreak", "epidemic",
        "pandemic", "quarantine", "mortality", "sars", "cov", "corona", "coronavirus",
        "ebola", "zika", "malaria", "dengue", "tuberculosis", "hiv", "aids", "influenza",
        "flu", "pneumonia", "asthma", "arthritis", "alzheimer", "dementia", "parkinson",
        "stroke", "obesity", "anemia", "leukemia", "lymphoma", "melanoma", "dose", "dosage"
    }
    
    weak_keywords = {
        "pressure", "heart", "temperature", "bmi", "health", "therapy", 
        "pulse", "respiratory", "admission", "discharge", "weight", "height",
        "fever", "cough", "fatigue", "pain", "death", "deaths", "recovered",
        "cases", "confirmed", "active", "incidence", "prevalence"
    }
    
    # Tokenize all column names into distinct words
    tokens = set()
    for c in df.columns:
        for word in re.findall(r'[a-z0-9]+', str(c).lower()):
            tokens.add(word)
            
    # Check column names first
    if any(kw in tokens for kw in strong_keywords):
        return True
        
    weak_count = sum(1 for kw in weak_keywords if kw in tokens)
    if weak_count >= 2:
        return True
        
    # If columns don't reveal it, check a sample of string values
    string_cols = df.select_dtypes(include=["object", "string"]).columns
    if not string_cols.empty:
        sample_df = df[string_cols].dropna().head(100)
        value_tokens = set()
        for col in string_cols:
            for val in sample_df[col].astype(str):
                for word in re.findall(r'[a-z0-9]+', val.lower()):
                    value_tokens.add(word)
                    
        if any(kw in value_tokens for kw in strong_keywords):
            return True
            
        weak_count_vals = sum(1 for kw in weak_keywords if kw in value_tokens)
        if weak_count_vals >= 3:
            return True

    return False
