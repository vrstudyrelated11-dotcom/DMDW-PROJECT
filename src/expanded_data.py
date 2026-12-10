from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# EXPANDED DATASET DIRECTORY
# ============================================================

def expanded_root(project_root):
    return Path(project_root) / "datasets" / "expanded"


# ============================================================
# FILE CHANGE DETECTION
# ============================================================

def get_expanded_signature(project_root):

    root = expanded_root(project_root)

    if not root.exists():
        return ()

    files = []

    for path in sorted(root.rglob("*.csv")):

        try:
            stat = path.stat()

            files.append((
                str(path),
                stat.st_mtime_ns,
                stat.st_size
            ))

        except OSError:
            continue

    return tuple(files)


# ============================================================
# CACHED CSV LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_expanded_csv(path, mtime, size):

    path = Path(path)

    encodings = (
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    )

    for encoding in encodings:

        try:

            return pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False
            )

        except UnicodeDecodeError:
            continue

        except Exception:

            try:

                return pd.read_csv(
                    path,
                    encoding=encoding,
                    low_memory=False,
                    on_bad_lines="skip"
                )

            except Exception:
                continue

    return pd.DataFrame()


# ============================================================
# DATASET DISCOVERY
# ============================================================

@st.cache_data(show_spinner="Indexing expanded datasets...")
def discover_expanded_cached(project_root, signature):

    root = expanded_root(project_root)

    records = []

    for file_info in signature:

        path = Path(file_info[0])

        mtime = file_info[1]

        size = file_info[2]

        try:

            df = load_expanded_csv(
                str(path),
                mtime,
                size
            )

            if df.empty:
                continue

            name = path.name.lower()

            # --------------------------------------------
            # DATASET CLASSIFICATION
            # --------------------------------------------

            if (
                "district" in name
                and ("1.1" in name or "1.2" in name)
            ):

                kind = "District Crime"

            elif any(
                word in name
                for word in (
                    "adsi",
                    "accident",
                    "suicid"
                )
            ):

                kind = "ADSI"

            elif (
                "psi" in name
                or "prison" in name
            ):

                kind = "Prison Statistics"

            elif (
                "cii" in name
                or "crime" in name
            ):

                kind = "Crime Statistics"

            else:

                kind = "Other"

            records.append({

                "name": path.name,

                "path": str(path),

                "kind": kind,

                "rows": len(df),

                "columns": len(df.columns),

                "data": df

            })

        except Exception:
            continue

    return records


# ============================================================
# MAIN DISCOVERY FUNCTION
# ============================================================

def discover_expanded(project_root):

    signature = get_expanded_signature(project_root)

    return discover_expanded_cached(
        str(project_root),
        signature
    )


# ============================================================
# NUMERIC COLUMN DETECTION
# ============================================================

def numeric_columns(df):

    if df is None or df.empty:
        return []

    numeric = []

    for column in df.columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if values.notna().any():

            numeric.append(column)

    return numeric