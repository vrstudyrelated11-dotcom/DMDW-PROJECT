from pathlib import Path
import pandas as pd
import streamlit as st

def expanded_root(project_root):
    return Path(project_root) / "datasets" / "expanded"

@st.cache_data(show_spinner=False)
def load_expanded_csv(path, mtime):
    path = Path(path)
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
        except Exception:
            try:
                return pd.read_csv(path, encoding=enc, low_memory=False, on_bad_lines="skip")
            except Exception:
                pass
    return pd.DataFrame()

def discover_expanded(project_root):
    root = expanded_root(project_root)
    records = []
    if not root.exists():
        return records
    for path in root.rglob("*.csv"):
        try:
            stat = path.stat()
            df = load_expanded_csv(str(path), stat.st_mtime)
            if df.empty:
                continue
            name = path.name.lower()
            if "district" in name and ("1.1" in name or "1.2" in name):
                kind = "District Crime"
            elif "adsi" in name or "accident" in name or "suicid" in name:
                kind = "ADSI"
            elif "psi" in name or "prison" in name:
                kind = "Prison Statistics"
            elif "cii" in name or "crime" in name:
                kind = "Crime Statistics"
            else:
                kind = "Other"
            records.append({"name": path.name, "path": str(path), "kind": kind,
                            "rows": len(df), "columns": len(df.columns), "data": df})
        except Exception:
            continue
    return records

def numeric_columns(df):
    return [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]
