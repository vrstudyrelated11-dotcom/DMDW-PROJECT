from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "raw"
PROCESSED_DIR = ROOT / "datasets" / "processed"
REPORT_DIR = ROOT / "reports"

def read_csv_safely(path):
    """Read NCRB CSV while preserving text labels and interpreting blank cells as NaN."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)

def clean_column_name(name):
    name = str(name).strip()
    name = re.sub(r"\s+", " ", name)
    return name

def load_all_datasets():
    result = {}
    if not RAW_DIR.exists():
        return result
    for path in sorted(RAW_DIR.glob("*.csv")):
        try:
            df = read_csv_safely(path)
            df.columns = [clean_column_name(c) for c in df.columns]
            result[path.name] = df
        except Exception as exc:
            print(f"Could not read {path.name}: {exc}")
    return result

def find_geo_column(df):
    for col in df.columns:
        low = col.lower()
        if "state/ut" in low or low == "state" or low == "city" or "city" == low.strip():
            return col
    return None

def numeric_columns(df):
    cols = []
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0 and converted.notna().sum() >= max(2, int(len(df)*0.3)):
            cols.append(col)
    return cols

def inspect_datasets(datasets):
    rows = []
    for name, df in datasets.items():
        rows.append({
            "file": name,
            "rows": len(df),
            "columns": len(df.columns),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_columns": len(numeric_columns(df)),
            "geography_column": find_geo_column(df) or "Not detected",
        })
    return pd.DataFrame(rows)

def clean_datasets(datasets):
    """Conservative cleaning: trim text, convert numeric-looking columns, retain NaNs."""
    cleaned = {}
    for name, original in datasets.items():
        df = original.copy()
        df.columns = [clean_column_name(c) for c in df.columns]
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        # Drop only exact duplicate rows; keep totals and aggregate rows for reporting.
        df = df.drop_duplicates().reset_index(drop=True)
        cleaned[name] = df
    return cleaned

def save_cleaned_datasets(datasets):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in datasets.items():
        df.to_csv(PROCESSED_DIR / name, index=False, encoding="utf-8-sig")

def make_quality_report(datasets):
    records = []
    for name, df in datasets.items():
        for col in df.columns:
            records.append({
                "file": name,
                "column": col,
                "dtype": str(df[col].dtype),
                "missing": int(df[col].isna().sum()),
                "unique_values": int(df[col].nunique(dropna=True)),
            })
    return pd.DataFrame(records)

def get_state_crime_data(datasets):
    """Return Table 5A.3 state/UT dataset with numeric crime fields.
    Excludes serial number and aggregate total columns from feature matrix.
    """
    matches = [ (n, d) for n, d in datasets.items() if "Table_5A.3" in n ]
    if not matches:
        return None, None, None
    name, df = matches[0]
    geo = find_geo_column(df)
    if geo is None:
        return name, None, None
    work = df.copy()
    work[geo] = work[geo].astype(str).str.strip()
    # Exclude serial-number column and explicit total columns to reduce double counting.
    feature_cols = []
    for col in work.columns:
        low = col.lower()
        if col == geo or "sl. no" in low or "total cognizable" in low:
            continue
        if "total)" in low or "(total)" in low or "total -" in low:
            continue
        vals = pd.to_numeric(work[col], errors="coerce")
        if vals.notna().sum() >= max(5, int(len(work)*0.5)):
            feature_cols.append(col)
            work[col] = vals
    # remove national/aggregate rows only if explicitly labelled as such
    bad = work[geo].str.contains(r"total|all india|india total", case=False, na=False)
    work = work.loc[~bad].copy()
    feature_cols = [c for c in feature_cols if work[c].notna().sum() > 0]
    return name, work, feature_cols

def is_bihar(value):
    return str(value).strip().lower() == "bihar"
