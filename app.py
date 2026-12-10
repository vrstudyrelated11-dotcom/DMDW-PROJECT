import sys
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import folium
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_utils import (
    load_all_datasets,
    inspect_datasets,
    clean_datasets,
    save_cleaned_datasets,
    make_quality_report,
    get_state_crime_data,
    find_geo_column
)

from src.expanded_data import discover_expanded, numeric_columns

from src.mining import (
    run_kmeans,
    run_dbscan,
    run_apriori,
    run_decision_tree
)


# ============================================================
# CONFIGURATION AND THEME
# ============================================================

st.set_page_config(
    page_title="CrimeScope | Crime Intelligence",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background:
    radial-gradient(circle at 10% 5%,rgba(29,78,216,.15),transparent 28%),
    radial-gradient(circle at 90% 10%,rgba(220,38,38,.10),transparent 25%),
    linear-gradient(135deg,#080d19 0%,#0c1424 50%,#101827 100%);
    color:#e5e7eb;
}

.block-container {
    padding-top:2rem;
    padding-bottom:3rem;
    max-width:1500px;
}

section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0b1220,#111c30);
    border-right:1px solid rgba(148,163,184,.15);
}

section[data-testid="stSidebar"] * {
    color:#e2e8f0;
}

section[data-testid="stSidebar"] [role="radio"] {
    padding:9px;
    border-radius:10px;
    transition:all .2s ease;
}

section[data-testid="stSidebar"] [role="radio"]:hover {
    background:rgba(59,130,246,.15);
}

.hero-container {
    position:relative;
    overflow:hidden;
    padding:32px;
    margin-bottom:28px;
    border-radius:22px;
    background:linear-gradient(
        120deg,
        rgba(30,41,59,.95),
        rgba(15,23,42,.92)
    );
    border:1px solid rgba(148,163,184,.20);
    box-shadow:
        0 15px 50px rgba(0,0,0,.30),
        inset 0 1px 0 rgba(255,255,255,.05);
}

.hero-eyebrow,
.section-label {
    color:#60a5fa;
    font-size:11px;
    font-weight:800;
    letter-spacing:2px;
    text-transform:uppercase;
    margin-bottom:8px;
}

.hero-eyebrow {
    font-size:12px;
    letter-spacing:3px;
}

.hero-title {
    color:white;
    font-size:38px;
    font-weight:800;
    margin:0;
}

.hero-subtitle,
.section-description {
    color:#94a3b8;
    font-size:13px;
    line-height:1.7;
    margin-top:10px;
}

.hero-status {
    display:inline-block;
    margin-top:18px;
    padding:7px 13px;
    color:#86efac;
    background:rgba(34,197,94,.10);
    border:1px solid rgba(34,197,94,.30);
    border-radius:30px;
    font-size:11px;
    font-weight:700;
    letter-spacing:1px;
}

h1,h2,h3,h4 {
    color:#f8fafc!important;
    font-weight:700!important;
}

p,li {
    color:#cbd5e1;
}

div[data-testid="stMetric"] {
    background:linear-gradient(
        145deg,
        rgba(30,41,59,.92),
        rgba(15,23,42,.92)
    );
    padding:18px;
    border-radius:16px;
    border:1px solid rgba(148,163,184,.17);
    box-shadow:0 8px 25px rgba(0,0,0,.18);
    transition:all .25s ease;
}

div[data-testid="stMetric"]:hover {
    transform:translateY(-3px);
    border-color:rgba(59,130,246,.55);
}

div[data-testid="stMetricLabel"] {
    color:#94a3b8!important;
    font-weight:600;
}

div[data-testid="stMetricValue"] {
    color:#f8fafc!important;
    font-weight:800;
}

.glass-card {
    background:rgba(30,41,59,.62);
    border:1px solid rgba(148,163,184,.17);
    border-radius:18px;
    padding:22px;
    margin-bottom:18px;
    box-shadow:0 10px 30px rgba(0,0,0,.15);
    backdrop-filter:blur(14px);
}

.stButton>button {
    background:linear-gradient(110deg,#2563eb,#1d4ed8);
    color:white!important;
    border:1px solid rgba(96,165,250,.35);
    border-radius:10px;
    padding:10px 20px;
    font-weight:700;
}

.stButton>button:hover {
    background:linear-gradient(110deg,#3b82f6,#2563eb);
    transform:translateY(-2px);
}

.stDownloadButton>button {
    background:rgba(15,23,42,.9);
    color:#93c5fd!important;
    border:1px solid rgba(59,130,246,.4);
    border-radius:9px;
}

.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"],
.stTextInput input,
.stNumberInput input {
    background:#111c30!important;
    color:#f8fafc!important;
}

div[data-testid="stDataFrame"] {
    border:1px solid rgba(148,163,184,.15);
    border-radius:12px;
    overflow:hidden;
}

div[data-testid="stAlert"] {
    border-radius:12px;
    border:1px solid rgba(148,163,184,.15);
}

button[data-baseweb="tab"] {
    color:#94a3b8;
    font-weight:600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color:#60a5fa;
}

hr {
    border-color:rgba(148,163,184,.16);
}

.footer-box {
    text-align:center;
    padding:22px;
    margin-top:35px;
    border-top:1px solid rgba(148,163,184,.15);
    color:#64748b;
    font-size:12px;
    line-height:1.8;
}

::-webkit-scrollbar {
    width:8px;
}

::-webkit-scrollbar-track {
    background:#0b1220;
}

::-webkit-scrollbar-thumb {
    background:#334155;
    border-radius:10px;
}

::-webkit-scrollbar-thumb:hover {
    background:#3b82f6;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def render_html(content):
    """Render HTML after removing indentation."""
    html = "\n".join(
        line.lstrip()
        for line in textwrap.dedent(content).splitlines()
    ).strip()

    st.markdown(html, unsafe_allow_html=True)


def show_section(title, description=None):
    render_html(f"""
    <div style="margin-bottom:20px;">
        <div class="section-label">CRIMESCOPE ANALYTICS</div>
        <h2 style="margin-bottom:5px;">{title}</h2>
        <div class="section-description">
            {description or ""}
        </div>
    </div>
    """)




def friendly_table_name(filename, family=""):
    """Turn source filenames into readable names for everyday users."""
    raw = Path(str(filename)).stem
    low = raw.lower()
    if "5a.3" in low:
        return "State & UT Crime Categories"
    if "5a.5" in low:
        return "Juvenile Crime Statistics by State"
    if "11.4" in low:
        return "Police Investigation & Chargesheet Statistics"
    if "13a.1" in low:
        return "Three-Year Crime and Investigation Trends"
    if "4b.1" in low:
        return "Selected-City Crime Statistics"
    if "4b.6" in low:
        return "Selected-City Court Case Statistics"
    if "5b.5" in low:
        return "Juvenile Statistics for Selected Cities"
    if "4a.7" in low:
        return "National Crime, Arrest & Conviction Statistics"
    if "10a.5" in low:
        return "National Court Disposal & Pendency Statistics"
    if "district" in low or "1.1" in low or "1.2" in low:
        return "District / Reporting-Unit Crime Records"
    if "adsi" in low or "accident" in low or "suicid" in low:
        return "Accident, Suicide & Related Statistics"
    if "prison" in low or "psi" in low:
        return "Prison Administration Statistics"
    if "2024" in low:
        return f"{family or 'Crime'} Statistics (2024)"
    if "2023" in low:
        return f"{family or 'Crime'} Statistics (2023)"
    if "2022" in low:
        return f"{family or 'Crime'} Statistics (2022)"
    if "2021" in low:
        return f"{family or 'Crime'} Statistics (2021)"
    cleaned = re.sub(r"[_\-]+", " ", raw)
    cleaned = re.sub(r"\b(table|ncrb|cii|csv)\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.title() or "Source Dataset"


def friendly_column_name(column):
    """Make column labels readable without changing the underlying data."""
    label = re.sub(r"\s+", " ", str(column)).strip()
    label = re.sub(r"^Col\.\s*(\d+)$", r"Column \1", label, flags=re.I)
    return label


def add_user_guide(title, purpose, steps, caution=None):
    """Consistent plain-language guidance at the top of each module."""
    with st.container(border=True):
        st.markdown(f"#### 💡 What you can learn here")
        st.write(purpose)
        st.markdown("**How to use this section**")
        st.write(" → ".join(steps))
        if caution:
            st.caption(f"Important: {caution}")


def show_plain_language_finding(text, label="What this result means"):
    with st.container(border=True):
        st.markdown(f"**🧭 {label}**")
        st.write(text)


def source_note(filename, family=""):
    with st.expander("ℹ️ Data source & technical details"):
        st.write(f"**Dataset:** {friendly_table_name(filename, family)}")
        st.caption(f"Original source file: {filename}")
        st.caption("Always check the reporting year, definitions and unit of measurement before comparing results.")


def style_plotly(fig, height=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbeafe"},
        margin={"l": 20, "r": 20, "t": 55, "b": 30}
    )

    if height:
        fig.update_layout(height=height)

    return fig


# ============================================================
# HERO
# ============================================================

render_html("""
<div class="hero-container">
    <div class="hero-eyebrow">
        UNDERSTAND INDIA'S REPORTED CRIME DATA
    </div>

    <h1 class="hero-title">🔎 CrimeScope</h1>

    <div class="hero-subtitle">
        Explore reported crime statistics, compare regions and understand patterns in the available data.
    </div>
</div>
""")


# ============================================================
# OPTIMIZED DATA LOADING
# ============================================================

def get_csv_signature(folder):

    folder = Path(folder)

    if not folder.exists():
        return ()

    files = []

    for path in sorted(folder.rglob("*.csv")):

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


@st.cache_data(show_spinner="Loading CrimeScope datasets...")
def load_original_data(signature):

    data = load_all_datasets()

    if not data:

        return (
            {},
            pd.DataFrame(),
            {}
        )

    summary = inspect_datasets(data)

    cleaned = clean_datasets(data)

    return data, summary, cleaned


# ------------------------------------------------------------
# ORIGINAL DATASETS
# ------------------------------------------------------------

raw_signature = get_csv_signature(
    ROOT / "datasets" / "raw"
)

data, summary, cleaned = load_original_data(
    raw_signature
)


if not data:

    st.error(
        "No CSV files found. Check datasets/raw/."
    )

    st.stop()


# ------------------------------------------------------------
# EXPANDED DATASETS
# ------------------------------------------------------------

expanded_records = discover_expanded(ROOT)


# ------------------------------------------------------------
# EXPANDED DATASET SUMMARY (CACHED)
# ------------------------------------------------------------

@st.cache_data(show_spinner=False)
def build_expanded_summary(signature):
    """Build the expanded-source catalogue once per dataset version."""
    rows = []

    for record in expanded_records:
        frame = record["data"]
        geo_col = next(
            (
                column
                for column in frame.columns
                if any(
                    token in str(column).lower()
                    for token in (
                        "state/ut", "state", "district", "city", "region", "unit"
                    )
                )
            ),
            None,
        )

        rows.append({
            "file": friendly_table_name(record["name"], record["kind"]),
            "source_file": record["name"],
            "rows": len(frame),
            "columns": len(frame.columns),
            "missing_cells": int(frame.isna().sum().sum()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "numeric_columns": len(numeric_columns(frame)),
            "geography_column": geo_col or "Not detected",
            "family": record["kind"],
            "source_group": "Expanded",
        })

    return pd.DataFrame(rows)


expanded_summary = build_expanded_summary(
    get_csv_signature(ROOT / "datasets" / "expanded")
)

# ------------------------------------------------------------
# ORIGINAL DATASET SUMMARY
# ------------------------------------------------------------

original_summary = summary.copy()
original_summary["source_file"] = original_summary["file"]
original_summary["file"] = original_summary["file"].map(
    lambda name: friendly_table_name(name, "NCRB")
)
original_summary["family"] = "Original NCRB"
original_summary["source_group"] = "Original"

# ------------------------------------------------------------
# COMBINED DATASET SUMMARY
# ------------------------------------------------------------

combined_summary = pd.concat(
    [original_summary, expanded_summary],
    ignore_index=True,
) if not expanded_summary.empty else original_summary


# ============================================================
# IN-APP STATE INTELLIGENCE REPORT
# ============================================================

def _normalise_geo_name(value):
    """Normalize geography labels for matching across source tables."""
    import re
    value = str(value).strip().casefold().replace("&", "and")
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def render_state_intelligence_report(report_state, cleaned_data, extra_records):
    """Render the selected state's report inside the current Streamlit page."""
    report_name, report_df, report_features = get_state_crime_data(cleaned_data)

    if report_df is None or not report_features:
        st.error("The primary state/UT crime table could not be loaded.")
        return

    report_geo = find_geo_column(report_df)
    state_key = _normalise_geo_name(report_state)
    matches = report_df[
        report_df[report_geo].astype(str).map(_normalise_geo_name) == state_key
    ]

    if matches.empty:
        st.error(f"No primary state/UT record found for {report_state}.")
        st.caption(f"Primary source checked: {report_name}")
        return

    report_row = matches.iloc[0]
    report_categories = pd.DataFrame({
        "Crime Category": report_features,
        "Reported Count": [
            pd.to_numeric(report_row[c], errors="coerce")
            for c in report_features
        ]
    }).dropna(subset=["Reported Count"])
    report_categories = report_categories.sort_values(
        "Reported Count", ascending=False
    )
    positive_categories = report_categories[
        report_categories["Reported Count"] > 0
    ]
    selected_count_sum = float(report_categories["Reported Count"].sum())
    total_categories = len(report_categories)
    nonzero_categories = int(
        (report_categories["Reported Count"] > 0).sum()
    )
    top_category = (
        report_categories.iloc[0] if not report_categories.empty else None
    )

    if st.button("← Back to India Map", key="back_to_india_map"):
        st.session_state["selected_intelligence_state"] = None
        st.session_state["last_state_map_click"] = None
        st.session_state["map_reset"] = st.session_state.get("map_reset", 0) + 1
        st.rerun()

    render_html(f"""
    <div class="hero-container" style="margin-top:8px;">
        <div class="hero-eyebrow">STATE INTELLIGENCE CENTRE · CRIMESCOPE</div>
        <h1 class="hero-title">🇮🇳 {report_state}</h1>
        <div class="hero-subtitle">
            State crime-category profile, national comparison and available
            supplementary reporting records.
        </div>
        <div class="hero-status">● STATE REPORT LOADED</div>
    </div>
    """)

    st.info(
        f"Figures are reported counts from "
        "the selected source table. Their sum is not a population-adjusted "
        "crime rate, prevalence estimate or safety score."
    )
    source_note(report_name, "Original NCRB")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Categories available", f"{total_categories:,}")
    r2.metric("Categories with values > 0", f"{nonzero_categories:,}")
    r3.metric(
        "Highest category count",
        f"{top_category['Reported Count']:,.0f}"
        if top_category is not None else "N/A"
    )
    r4.metric("Sum of selected counts", f"{selected_count_sum:,.0f}")

    st.divider()
    show_section(
        "Crime Category Profile",
        "Reported category counts in the primary NCRB state/UT table."
    )

    chart_left, chart_right = st.columns([1.2, 1], gap="large")
    with chart_left:
        bar_data = report_categories.head(15).sort_values(
            "Reported Count", ascending=True
        )
        if not bar_data.empty:
            bar_fig = px.bar(
                bar_data,
                x="Reported Count",
                y="Crime Category",
                orientation="h",
                text="Reported Count",
                title=f"{report_state} · Top 15 reported categories",
                color="Reported Count",
                color_continuous_scale=["#1d4ed8", "#38bdf8", "#f97316"]
            )
            bar_fig.update_traces(
                texttemplate="%{text:,.0f}", textposition="outside",
                cliponaxis=False
            )
            style_plotly(bar_fig, height=570)
            bar_fig.update_layout(
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_title="Reported count",
                title_x=0.02
            )
            st.plotly_chart(bar_fig, use_container_width=True)
    with chart_right:
        pie_data = positive_categories.head(8)
        if not pie_data.empty:
            pie_fig = px.pie(
                pie_data,
                names="Crime Category",
                values="Reported Count",
                hole=0.52,
                title="Share among the top 8 non-zero categories",
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            pie_fig.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate="%{label}<br>%{value:,.0f} reported<extra></extra>"
            )
            style_plotly(pie_fig, height=470)
            pie_fig.update_layout(
                legend_title_text="Crime category",
                title_x=0.02
            )
            st.plotly_chart(pie_fig, use_container_width=True)
        else:
            st.warning("No positive category values are available for a share chart.")

        zero_count = int(
            (report_categories["Reported Count"] == 0).sum()
        )
        st.metric("Categories with zero reported count", f"{zero_count:,}")

    st.divider()
    show_section(
        "Complete Crime Category Register",
        "All numerical crime-category fields available for this state in the selected source."
    )
    st.dataframe(
        report_categories,
        use_container_width=True,
        hide_index=True,
        height=min(680, max(260, 38 * (len(report_categories) + 1)))
    )
    st.download_button(
        f"⬇ Download {report_state} crime category report",
        report_categories.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{_normalise_geo_name(report_state).replace(' ', '_')}_crime_report.csv",
        mime="text/csv",
        key="download_full_state_report"
    )

    st.divider()
    show_section(
        "National State / UT Comparison",
        "Contextual comparison using the same selected category fields from the primary source."
    )
    comparison = report_df[[report_geo] + report_features].copy()
    for col in report_features:
        comparison[col] = pd.to_numeric(comparison[col], errors="coerce")
    comparison["Selected category count sum"] = comparison[
        report_features
    ].sum(axis=1, min_count=1)
    comparison = comparison.sort_values(
        "Selected category count sum", ascending=False
    )
    st.caption(
        "The comparison total sums the selected source columns only. "
        "It is not standardized by population and should not be interpreted "
        "as a crime-risk or safety ranking."
    )

    compare_left, compare_right = st.columns([1.1, 1], gap="large")
    with compare_left:
        compare_chart = px.bar(
            comparison.head(12).sort_values(
                "Selected category count sum", ascending=True
            ),
            x="Selected category count sum",
            y=report_geo,
            orientation="h",
            title="12 highest state/UT totals in selected categories",
            color="Selected category count sum",
            color_continuous_scale=["#1e40af", "#0ea5e9", "#f59e0b"]
        )
        style_plotly(compare_chart, height=500)
        compare_chart.update_layout(
            coloraxis_showscale=False,
            yaxis_title="",
            xaxis_title="Sum of selected reported counts"
        )
        st.plotly_chart(compare_chart, use_container_width=True)
    with compare_right:
        st.markdown("#### Selected state position")
        selected_rank = int(
            (comparison["Selected category count sum"] >
             selected_count_sum).sum()
        ) + 1
        st.metric(
            "Position by selected-category sum",
            f"{selected_rank} / {len(comparison)}"
        )
        st.caption(
            "This is a descriptive ordering of source-table sums only; "
            "it is not a rate-based ranking."
        )
        st.dataframe(
            comparison[[report_geo, "Selected category count sum"]],
            use_container_width=True,
            hide_index=True,
            height=420
        )

    with st.expander("View full state comparison table"):
        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "Download state comparison CSV",
            comparison.to_csv(index=False).encode("utf-8-sig"),
            file_name="state_ut_comparison_selected_categories.csv",
            mime="text/csv",
            key="download_state_comparison"
        )

    st.divider()
    show_section(
        "Supplementary State / District Records",
        "Matching records from separately indexed expanded source tables. "
        "Each source remains independent because years, definitions and reporting units can differ."
    )
    extra_found = 0
    for rec in extra_records:
        frame = rec["data"]
        state_col = next(
            (c for c in frame.columns if "state" in str(c).lower()),
            None
        )
        if state_col is None:
            continue

        state_rows = frame[
            frame[state_col].astype(str).map(_normalise_geo_name) == state_key
        ].copy()
        if state_rows.empty:
            continue

        extra_found += 1
        district_col = next(
            (c for c in state_rows.columns if "district" in str(c).lower()),
            None
        )
        with st.expander(
            f"{rec['kind']} · {friendly_table_name(rec['name'], rec['kind'])} · {len(state_rows):,} matching rows",
            expanded=(extra_found == 1)
        ):
            st.caption(
                "Check the source's reporting-unit labels. Some tables may "
                "contain totals, special units or railway reporting units; "
                "not every row is necessarily an administrative district."
            )
            numeric_cols = numeric_columns(state_rows)
            if numeric_cols:
                measure_labels = [friendly_column_name(c) for c in numeric_cols]
                measure_label = st.selectbox(
                    "Choose what you want to compare",
                    measure_labels,
                    key=f"state_report_measure_{extra_found}"
                )
                measure = numeric_cols[measure_labels.index(measure_label)]
                chart_frame = state_rows.copy()
                chart_frame[measure] = pd.to_numeric(
                    chart_frame[measure], errors="coerce"
                )
                chart_frame = chart_frame.dropna(subset=[measure])
                if district_col and district_col in chart_frame.columns:
                    chart_frame = chart_frame.nlargest(20, measure)
                    unit_label = district_col
                    extra_fig = px.bar(
                        chart_frame.sort_values(measure, ascending=True),
                        x=measure,
                        y=unit_label,
                        orientation="h",
                        title=f"{measure} by source reporting unit",
                        color=measure,
                        color_continuous_scale=["#1d4ed8", "#38bdf8", "#f97316"]
                    )
                    style_plotly(extra_fig, height=max(360, min(650, 28 * len(chart_frame))))
                    extra_fig.update_layout(
                        coloraxis_showscale=False,
                        yaxis_title="Source reporting unit",
                        xaxis_title=measure
                    )
                    st.plotly_chart(extra_fig, use_container_width=True)
                else:
                    st.caption(
                        "No explicit district field was detected; the table "
                        "is shown as source records without a district chart."
                    )
            st.dataframe(
                state_rows.head(1000),
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "Download matching source records",
                state_rows.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{_normalise_geo_name(report_state).replace(' ', '_')}_{rec['name']}",
                mime="text/csv",
                key=f"download_state_extra_{extra_found}"
            )

    if extra_found == 0:
        st.info(
            "No expanded table with an explicit matching state field was "
            "found for this state. The primary state report remains available."
        )

    with st.expander("View primary source record"):
        st.dataframe(matches, use_container_width=True, hide_index=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html("""
    <div style="padding:10px 0 20px 0;">
        <div style="
            font-size:22px;
            font-weight:800;
            color:#60a5fa;
        ">
            🔎 CRIMESCOPE
        </div>

        <div style="
            color:#64748b;
            font-size:11px;
            letter-spacing:2px;
        ">
            INTELLIGENCE CONSOLE
        </div>
    </div>
    """)

    st.divider()

    st.markdown("### Explore CrimeScope")
    st.caption("Choose a topic. Each page explains its findings in simple language.")

    page = st.radio(
        "Select module",
        [
            "Overview",
            "Dataset Library",
            "India & Bihar Explorer",
            "Crime Category Analysis",
            "Similar Crime Patterns",
            "Unusual Data Patterns",
            "Crime Categories Together",
            "Explain the Data Patterns",
            "City & Court Analysis",
            "Year-wise Trends",
            "Download Reports",
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### System Status")

    st.success("Dataset connection active")

    st.caption(f"Original CSV files loaded: {len(data)}")
    st.caption(f"Expanded CSV files indexed: {len(expanded_records)}")

    st.caption("Source: NCRB Crime in India 2023")

    st.divider()

    st.caption("CrimeScope Academic Project")


# ============================================================
# 1. OVERVIEW
# ============================================================

if page == "Overview":

    show_section(
        "India Crime Data at a Glance",
        "Start here to understand what information is available in CrimeScope."
    )
    add_user_guide(
        "Overview",
        "This dashboard introduces the available crime, police, court and prison statistics. It is a guide to the data library, not a live crime-monitoring feed.",
        ["Review the available data", "Open a topic from the left menu", "Read the explanation below each chart"],
        "The number of records in a dataset is not the number of crimes. Different tables measure different things."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("All CSV Tables", len(combined_summary))
    c2.metric("Total Source Rows", f"{int(combined_summary['rows'].sum()):,}")
    c3.metric("Total Source Columns", f"{int(combined_summary['columns'].sum()):,}")
    c4.metric("Missing Cells", f"{int(combined_summary['missing_cells'].sum()):,}")
    st.caption(
        f"Includes {len(data):,} original tables and {len(expanded_records):,} additional tables. "
        "Tables remain independent because their years, definitions and reporting units differ."
    )
    show_plain_language_finding(
        "The totals above describe the size of the data library, not the amount of crime. "
        "To explore crime patterns, open the state explorer or crime-category analysis."
    )

    render_html("""
    <div class="glass-card">
        <div class="section-label">DATA INTELLIGENCE</div>
        <h3>Dataset Inventory</h3>
        <p class="section-description">
            Overview of the NCRB datasets available in CrimeScope.
        </p>
    </div>
    """)

    display_summary = combined_summary.drop(columns=["source_file"], errors="ignore").rename(columns={
        "file": "Dataset",
        "rows": "Number of records",
        "columns": "Number of fields",
        "missing_cells": "Missing values",
        "duplicate_rows": "Repeated records",
        "numeric_columns": "Number of numeric measures",
        "geography_column": "Location field",
        "family": "Data category",
        "source_group": "Collection"
    })
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Which datasets contain the most records?")
        st.caption("This compares dataset sizes only. It does not show which place has more crime.")

        fig = px.bar(
            combined_summary.sort_values("rows", ascending=False).head(30),
            x="file",
            y="rows",
            title="Largest 30 source tables by record count"
        )

        style_plotly(fig)
        fig.update_layout(xaxis_tickangle=-45)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.markdown("### Which datasets contain the most information fields?")
        st.caption("A larger table is not necessarily more complete or more useful.")

        fig = px.bar(
            combined_summary.sort_values("columns", ascending=False).head(30),
            x="file",
            y="columns",
            title="Largest 30 source tables by column count"
        )

        style_plotly(fig)
        fig.update_layout(xaxis_tickangle=-45)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Project Objectives")

    col1, col2 = st.columns(2)

    with col1:

        render_html("""
        <div class="glass-card">
            <h4>🌐 National Analysis</h4>
            <p>
                Explore state and UT crime statistics and
                compare available crime categories.
            </p>

            <h4>📍 Bihar Intelligence</h4>
            <p>
                Examine Bihar's reported crime-category
                profile against other states.
            </p>
        </div>
        """)

    with col2:

        render_html("""
        <div class="glass-card">
            <h4>🧠 Data Mining</h4>
            <p>
                Apply K-Means, DBSCAN, Apriori and
                Decision Tree techniques.
            </p>

            <h4>⚖️ Justice Statistics</h4>
            <p>
                Examine investigation, juvenile,
                arrest and court-disposal statistics.
            </p>
        </div>
        """)

    st.warning(
        "The available files contain state/UT tables, selected-city "
        "tables and national crime-head aggregates. They do not provide "
        "comprehensive district-level coverage."
    )

    st.info(
        "Registered cases, persons arrested, persons convicted "
        "and court cases are different statistical measures."
    )


# ============================================================
# 2. DATASET INSPECTION
# ============================================================

elif page == "Dataset Library":

    show_section(
        "Explore the Data Library",
        "Find out what information each dataset contains and whether it is complete enough to analyse."
    )
    add_user_guide(
        "Dataset Library",
        "Use this page when you want to know where the numbers come from, what years they cover and whether any values are missing.",
        ["Choose a clearly named dataset", "Check its size and missing values", "Preview the records", "Open technical details only if needed"]
    )

    st.markdown("### Available datasets")
    library_summary = combined_summary.drop(columns=["source_file"], errors="ignore").rename(columns={
        "file": "Dataset name",
        "rows": "Records",
        "columns": "Fields",
        "missing_cells": "Missing values",
        "duplicate_rows": "Repeated records",
        "numeric_columns": "Numeric measures",
        "geography_column": "Location field",
        "family": "Data category",
        "source_group": "Collection"
    })
    st.dataframe(library_summary, use_container_width=True, hide_index=True)

    dataset_names = list(cleaned.keys())
    dataset_labels = [friendly_table_name(n, "NCRB") for n in dataset_names]
    selected_label = st.selectbox("Choose a dataset", dataset_labels, key="dataset_library_choice")
    selected = dataset_names[dataset_labels.index(selected_label)]
    df = cleaned[selected]
    source_note(selected, "Original NCRB")

    a, b, c = st.columns(3)

    a.metric("Number of records", f"{len(df):,}")
    b.metric("Information fields", f"{len(df.columns):,}")
    c.metric("Repeated records", f"{int(df.duplicated().sum()):,}")

    st.markdown("### What information does this dataset contain?")
    details = pd.DataFrame({
        "Information field": [friendly_column_name(x) for x in df.columns],
        "Data format": [str(df[x].dtype) for x in df.columns],
        "Missing entries": [int(df[x].isna().sum()) for x in df.columns],
        "Different values": [int(df[x].nunique(dropna=True)) for x in df.columns]
    })
    st.dataframe(details, use_container_width=True, hide_index=True)
    with st.expander("View sample records"):
        st.dataframe(df.head(15), use_container_width=True)
    with st.expander("View technical column names"):
        st.code("\n".join(map(str, df.columns)), language="text")

    st.divider()
    st.markdown("### Integrated Dataset Library")
    st.caption("Original NCRB tables and expanded NCRB, ADSI, district and prison tables are indexed together here.")
    if expanded_records:
        inventory = pd.DataFrame([
            {
                "Dataset": friendly_table_name(r["name"], r["kind"]),
                "Category": r["kind"],
                "Records": r["rows"],
                "Fields": r["columns"],
                "Source file": r["name"]
            }
            for r in expanded_records
        ])
        x1, x2, x3 = st.columns(3)
        x1.metric("Additional CSV tables", len(inventory))
        x2.metric("Additional rows", f"{inventory['Records'].sum():,}")
        x3.metric("Dataset categories", inventory["Category"].nunique())
        family_filter = st.multiselect(
            "Filter integrated dataset family",
            sorted(inventory["Category"].unique()),
            default=sorted(inventory["Category"].unique()),
            key="integrated_family_filter"
        )
        visible_inventory = inventory[inventory["Category"].isin(family_filter)]
        st.dataframe(visible_inventory.drop(columns=["Source file"]), use_container_width=True, hide_index=True)
        with st.expander("Show original source filenames"):
            st.dataframe(visible_inventory[["Dataset", "Source file"]], use_container_width=True, hide_index=True)
        expanded_choices = [r for r in expanded_records if r["kind"] in family_filter]
        expanded_labels = [f"{r['kind']} · {friendly_table_name(r['name'], r['kind'])}" for r in expanded_choices]
        chosen_expanded_label = st.selectbox(
            "Inspect an additional source table",
            ["Choose a table..."] + expanded_labels,
            key="integrated_table_choice"
        )
        if chosen_expanded_label != "Choose a table...":
            chosen_index = expanded_labels.index(chosen_expanded_label)
            chosen_expanded = expanded_choices[chosen_index]
            extra_df = chosen_expanded["data"].copy()
            st.caption(f"{friendly_table_name(chosen_expanded['name'], chosen_expanded['kind'])} · {len(extra_df):,} records")
            st.dataframe(extra_df.head(100), use_container_width=True, hide_index=True)
            source_note(chosen_expanded["name"], chosen_expanded["kind"])
            st.download_button(
                "Download inspected table",
                extra_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=chosen_expanded["name"],
                mime="text/csv",
                key="integrated_table_download"
            )
    else:
        st.warning("No additional tables detected. Check datasets/expanded/.")


# ============================================================
# 3. INDIA EXPLORER AND DATA MINING
# ============================================================

elif page in [
    "India & Bihar Explorer",
    "Crime Category Analysis",
    "Similar Crime Patterns",
    "Unusual Data Patterns",
    "Crime Categories Together",
    "Explain the Data Patterns"
]:

    name, state_df, features = get_state_crime_data(cleaned)

    if state_df is None or not features:
        st.error(
            "Table 5A.3 or usable numerical crime-category "
            "columns could not be found."
        )
        st.stop()

    geo = find_geo_column(state_df)

    st.caption(
        f"Main dataset: {friendly_table_name(name, 'NCRB')} · "
        f"{len(state_df)} geographical records · {len(features)} available measures"
    )
    source_note(name, "Original NCRB")

    # Unified source selector for data-mining modules. The original
    # state/UT dataset remains the default and all original modules remain.
    if page in ["Crime Category Analysis", "Similar Crime Patterns", "Unusual Data Patterns",
                "Crime Categories Together", "Explain the Data Patterns"]:
        # Build only tables with at least two numeric indicators and enough rows.
        usable_records = []
        for record in expanded_records:
            nums = numeric_columns(record["data"])
            if len(nums) >= 2 and len(record["data"]) >= 10:
                usable_records.append(record)
        analysis_families = ["Original NCRB"] + sorted({r["kind"] for r in usable_records})
        selected_family = st.selectbox(
            "What kind of information do you want to analyse?", analysis_families,
            key=f"analysis_family_{page}"
        )
        family_records = [r for r in usable_records if r["kind"] == selected_family]
        source_options = (["National state & UT crime categories"] if selected_family == "Original NCRB" else []) + [
            f"{r['kind']} · {friendly_table_name(r['name'], r['kind'])}" for r in family_records
        ]
        selected_source = st.selectbox(
            "Choose a specific dataset",
            source_options,
            help="Choose a clearly named table. Each source is analysed separately and is not mixed with other tables.",
            key=f"analysis_source_{page}"
        )
        if selected_source != "National state & UT crime categories":
            selected_record = family_records[source_options.index(selected_source) - (1 if selected_family == "Original NCRB" else 0)]
            selected_df = selected_record["data"].copy()
            candidate_geo = next((c for c in selected_df.columns if "district" in c.lower()), None)
            if candidate_geo is None:
                candidate_geo = next((c for c in selected_df.columns if any(t in c.lower() for t in
                                      ["city", "state/ut", "state", "unit", "region", "area"])), None)
            if candidate_geo is None:
                candidate_geo = "Source_Record"
                selected_df[candidate_geo] = [f"Record {i+1}" for i in range(len(selected_df))]
            selected_features = []
            for col in numeric_columns(selected_df):
                low = col.lower()
                if col == candidate_geo or any(t in low for t in
                    ["serial", "sl. no", "s.no", "code", "year", "rank"]):
                    continue
                vals = pd.to_numeric(selected_df[col], errors="coerce")
                if vals.nunique(dropna=True) > 1:
                    selected_features.append(col)
            if selected_features:
                state_df = selected_df
                geo = candidate_geo
                features = selected_features
                st.caption(
                    f"Selected source: {selected_record['name']} · "
                    f"{len(state_df):,} records · {len(features)} numeric indicators. "
                    "This table is analysed independently; its units and definitions are not merged with other sources."
                )
            else:
                st.warning("This source has no usable varying numeric indicators; using the original NCRB state/UT dataset.")

    # ========================================================
    # INDIA EXPLORER
    # ========================================================

    if page == "India & Bihar Explorer":

        show_section(
            "India & State Intelligence Explorer",
            "Click a state/UT marker to open its dedicated "
            "State Intelligence Centre."
        )

        # A selected marker replaces the map with the report in this same app view.
        selected_state = st.session_state.get("selected_intelligence_state")
        if selected_state:
            render_state_intelligence_report(
                selected_state, cleaned, expanded_records
            )
            st.stop()

        # Additional geographical intelligence is available alongside
        # the preserved original state map. Tables are selected independently.
        geo_records = [r for r in expanded_records if any(
            token in str(c).lower() for c in r["data"].columns
            for token in ("state/ut", "state", "district", "city")
        ) and len(r["data"]) >= 3]
        if geo_records:
            with st.expander("Expanded state / district intelligence", expanded=False):
                geo_labels = [f"{r['kind']} · {friendly_table_name(r['name'], r['kind'])}" for r in geo_records]
                geo_choice_label = st.selectbox(
                    "Choose an expanded geographical source",
                    geo_labels,
                    key="explorer_expanded_geo_source"
                )
                geo_choice_index = geo_labels.index(geo_choice_label)
                geo_choice = geo_records[geo_choice_index]
                geo_frame = geo_choice["data"].copy()
                state_col = next((c for c in geo_frame.columns if "state" in str(c).lower()), None)
                district_col = next((c for c in geo_frame.columns if "district" in str(c).lower()), None)
                if state_col:
                    state_values = sorted(geo_frame[state_col].dropna().astype(str).unique())
                    chosen_state = st.selectbox("Filter State / UT", ["All"] + state_values, key="explorer_expanded_state")
                    if chosen_state != "All":
                        geo_frame = geo_frame[geo_frame[state_col].astype(str) == chosen_state]
                if district_col:
                    st.caption("Rows may include totals, special units or railway reporting units. Check source labels before treating each row as an administrative district.")
                st.caption(f"{geo_choice['name']} · {len(geo_frame):,} displayed records")
                st.dataframe(geo_frame.head(500), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download filtered geographical records",
                    geo_frame.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"filtered_{geo_choice['name']}",
                    mime="text/csv",
                    key="download_expanded_geo"
                )

        # ----------------------------------------------------
        # STATE COORDINATES
        # ----------------------------------------------------

        state_coordinates = {

            "andhra pradesh": (15.91, 79.74),
            "arunachal pradesh": (28.22, 94.73),
            "assam": (26.20, 92.94),
            "bihar": (25.96, 85.27),
            "chhattisgarh": (21.28, 81.87),
            "goa": (15.30, 74.12),
            "gujarat": (22.26, 71.19),
            "haryana": (29.06, 76.09),
            "himachal pradesh": (31.10, 77.17),
            "jharkhand": (23.61, 85.28),
            "karnataka": (15.32, 75.71),
            "kerala": (10.85, 76.27),
            "madhya pradesh": (22.97, 78.66),
            "maharashtra": (19.75, 75.71),
            "manipur": (24.66, 93.91),
            "meghalaya": (25.47, 91.37),
            "mizoram": (23.16, 92.94),
            "nagaland": (26.16, 94.56),
            "odisha": (20.95, 85.10),
            "punjab": (31.15, 75.34),
            "rajasthan": (27.02, 74.22),
            "sikkim": (27.53, 88.51),
            "tamil nadu": (11.13, 78.66),
            "telangana": (18.11, 79.02),
            "tripura": (23.94, 91.99),
            "uttar pradesh": (26.85, 80.95),
            "uttarakhand": (30.07, 79.02),
            "west bengal": (22.99, 87.85),

            "andaman and nicobar islands": (11.74, 92.66),
            "andaman & nicobar islands": (11.74, 92.66),

            "chandigarh": (30.73, 76.78),

            "dadra and nagar haveli and daman and diu": (20.18, 73.02),

            "delhi": (28.61, 77.21),
            "nct of delhi": (28.61, 77.21),

            "jammu and kashmir": (33.45, 76.24),
            "jammu & kashmir": (33.45, 76.24),

            "ladakh": (34.15, 77.58),
            "lakshadweep": (10.57, 72.64),
            "puducherry": (11.94, 79.81)
        }

        # ----------------------------------------------------
        # MAP METRIC
        # ----------------------------------------------------

        map_metric_labels = [friendly_column_name(c) for c in features]
        map_metric_label = st.selectbox(
            "Which crime category should the map show?",
            map_metric_labels,
            key="interactive_map_metric"
        )
        map_metric = features[map_metric_labels.index(map_metric_label)]

        map_df = state_df.copy()

        map_df["_geo_key"] = (
            map_df[geo]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )

        map_df["Latitude"] = map_df["_geo_key"].map(
            lambda key: state_coordinates.get(
                key,
                (np.nan, np.nan)
            )[0]
        )

        map_df["Longitude"] = map_df["_geo_key"].map(
            lambda key: state_coordinates.get(
                key,
                (np.nan, np.nan)
            )[1]
        )

        map_df[map_metric] = pd.to_numeric(
            map_df[map_metric],
            errors="coerce"
        )

        map_df = map_df.dropna(
            subset=["Latitude", "Longitude"]
        ).copy()

        # ----------------------------------------------------
        # MAP HEADER
        # ----------------------------------------------------

        render_html("""
        <div class="glass-card">
            <div class="section-label">
                NATIONAL GEOGRAPHICAL INTELLIGENCE
            </div>

            <h3>🇮🇳 Interactive India Crime Map</h3>

            <p class="section-description">
                Click any state/UT marker to open its full report in this app screen.
                Bihar is highlighted in red.
            </p>
        </div>
        """)

        # ----------------------------------------------------
        # CREATE MAP
        # ----------------------------------------------------

        india_map = folium.Map(
            location=[22.5, 82.5],
            zoom_start=4,
            tiles="OpenStreetMap",
            control_scale=True
        )

        # ----------------------------------------------------
        # ADD STATE MARKERS
        # ----------------------------------------------------

        for _, row in map_df.iterrows():

            state_name = str(row[geo])
            state_key = row["_geo_key"]

            value = row[map_metric]

            value = (
                0.0
                if pd.isna(value)
                else float(value)
            )

            is_bihar = state_key == "bihar"

            marker_color = (
                "#ef4444"
                if is_bihar
                else "#3b82f6"
            )

            marker_size = (
                11
                if is_bihar
                else 7
            )

            popup_html = f"""
            <div style="
                font-family:Arial;
                width:210px;
                color:#111827;
            ">

                <h4>{state_name}</h4>

                <b>{map_metric}</b>

                <h3 style="color:#dc2626;">
                    {value:,.0f}
                </h3>

                <p>
                    Click this marker to open the
                    State Intelligence Centre.
                </p>

            </div>
            """

            folium.CircleMarker(
                location=[
                    row["Latitude"],
                    row["Longitude"]
                ],

                radius=marker_size,

                color=marker_color,

                weight=2,

                fill=True,

                fill_color=marker_color,

                fill_opacity=0.9,

                tooltip=f"Open {state_name} Intelligence Centre",

                popup=folium.Popup(
                    popup_html,
                    max_width=260
                )

            ).add_to(india_map)

        # ----------------------------------------------------
        # DISPLAY MAP
        # ----------------------------------------------------

        map_result = st_folium(
            india_map,
            width=None,
            height=610,
            returned_objects=["last_object_clicked"],
            key=f"crimescope_india_interactive_map_{st.session_state.get('map_reset', 0)}"
        )

        st.caption(
            "Blue markers represent states/UTs; Bihar is red. "
            "Marker positions are approximate state/UT centres, "
            "not official boundaries."
        )

        # ----------------------------------------------------
        # STATE SELECTION — IN-APP NAVIGATION
        # ----------------------------------------------------

        if "selected_intelligence_state" not in st.session_state:
            st.session_state["selected_intelligence_state"] = None

        if "last_state_map_click" not in st.session_state:
            st.session_state["last_state_map_click"] = None

        clicked = (
            map_result.get("last_object_clicked")
            if isinstance(map_result, dict)
            else None
        )

        if isinstance(clicked, dict):
            lat = clicked.get("lat")
            lon = clicked.get("lng")

            if lat is not None and lon is not None:
                click_signature = (round(float(lat), 5), round(float(lon), 5))

                if click_signature != st.session_state["last_state_map_click"]:
                    st.session_state["last_state_map_click"] = click_signature

                    distances = (
                        (map_df["Latitude"] - float(lat)) ** 2
                        + (map_df["Longitude"] - float(lon)) ** 2
                    )
                    nearest_index = distances.idxmin()

                    # Accept only clicks close to a plotted state/UT marker.
                    if float(distances.loc[nearest_index]) < 0.001:
                        st.session_state["selected_intelligence_state"] = str(
                            map_df.loc[nearest_index, geo]
                        )
                        st.rerun()

        render_html("""
        <div class="glass-card" style="text-align:center; padding:28px;">
            <div style="font-size:38px;">🇮🇳</div>
            <h3>State Intelligence Report</h3>
            <p class="section-description">
                Select a state/UT marker. Its full intelligence dashboard
                will replace this map inside the same CrimeScope screen.
            </p>
        </div>
        """)

    # ========================================================
    # CRIME CATEGORY ANALYSIS
    # ========================================================

    elif page == "Crime Category Analysis":

        show_section(
            "Crime Category Analysis",
            "Compare reported counts for an individual crime category "
            "across available states and UTs."
        )

        feature_labels = [friendly_column_name(c) for c in features]
        selected_feature_label = st.selectbox("Which crime category do you want to explore?", feature_labels)
        selected_feature = features[feature_labels.index(selected_feature_label)]

        plot_df = state_df[
            [geo, selected_feature]
        ].copy()

        plot_df[selected_feature] = pd.to_numeric(
            plot_df[selected_feature],
            errors="coerce"
        )

        plot_df = plot_df.dropna().sort_values(
            selected_feature,
            ascending=False
        )

        fig = px.bar(
            plot_df,
            x=geo,
            y=selected_feature,
            title=f"{selected_feature} by State/UT"
        )

        style_plotly(fig)

        fig.update_layout(
            xaxis_tickangle=-60
        )

        fig.update_layout(xaxis_title="State / UT", yaxis_title="Reported cases / records")
        st.plotly_chart(fig, use_container_width=True)
        highest = plot_df.iloc[0]
        show_plain_language_finding(
            f"{highest[geo]} has the highest reported count for {friendly_column_name(selected_feature)} "
            f"in the records shown ({highest[selected_feature]:,.0f}). This is a count comparison, "
            "not a population-adjusted rate or a measure of personal safety."
        )

        st.markdown("### Category Data")

        st.dataframe(
            plot_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.markdown("### Explore the relationship between two categories")
        st.caption("Each dot represents one state/UT. Select two categories to see whether their reported counts move together in this dataset.")
        if len(features) >= 2:
            scatter_left, scatter_right = st.columns(2)
            with scatter_left:
                x_label = st.selectbox(
                    "Horizontal axis", feature_labels, index=0, key="category_scatter_x"
                )
            with scatter_right:
                default_y = 1 if len(feature_labels) > 1 else 0
                y_label = st.selectbox(
                    "Vertical axis", feature_labels, index=default_y, key="category_scatter_y"
                )
            x_feature = features[feature_labels.index(x_label)]
            y_feature = features[feature_labels.index(y_label)]
            if x_feature == y_feature:
                st.info("Choose two different crime categories to compare them.")
            else:
                scatter_data = state_df[[geo, x_feature, y_feature]].copy()
                scatter_data[x_feature] = pd.to_numeric(scatter_data[x_feature], errors="coerce")
                scatter_data[y_feature] = pd.to_numeric(scatter_data[y_feature], errors="coerce")
                scatter_data = scatter_data.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_feature, y_feature])
                if len(scatter_data) >= 3:
                    scatter_fig = px.scatter(
                        scatter_data, x=x_feature, y=y_feature, hover_name=geo,
                        title="How the two reported counts compare across states/UTs",
                        labels={x_feature: friendly_column_name(x_feature), y_feature: friendly_column_name(y_feature)}
                    )
                    scatter_fig.update_traces(marker={"size": 11, "opacity": 0.8})
                    style_plotly(scatter_fig, height=470)
                    st.plotly_chart(scatter_fig, use_container_width=True)
                    corr = scatter_data[[x_feature, y_feature]].corr(method="pearson").iloc[0, 1]
                    if pd.notna(corr):
                        strength = "strong" if abs(corr) >= 0.7 else "moderate" if abs(corr) >= 0.4 else "weak"
                        direction = "positive" if corr > 0 else "negative" if corr < 0 else "no"
                        show_plain_language_finding(
                            f"In these records, the two selected categories show a {strength} {direction} linear relationship "
                            f"(correlation {corr:.2f}). This describes how the counts vary together; it does not mean one category causes the other. "
                            "Differences in population, reporting and other factors are not adjusted for here."
                        )
                else:
                    st.info("There are not enough complete state/UT records to draw this comparison.")

    # ========================================================
    # K-MEANS
    # ========================================================

    elif page == "Similar Crime Patterns":

        show_section(
            "K-Means Clustering Intelligence",
            "Group states/UTs based on similarities "
            "in selected crime-category profiles."
        )

        k = st.slider(
            "How many groups should the model try to create?",
            2,
            min(8, max(2, len(state_df) - 1)),
            min(4, max(2, len(state_df) - 1))
        )

        if st.button("Find similar data groups", type="primary"):

            try:

                result, score, used = run_kmeans(
                    state_df,
                    features,
                    k
                )

                st.session_state["kmeans_result"] = result
                st.session_state["kmeans_score"] = score

            except Exception as e:

                st.error(str(e))

        if "kmeans_result" in st.session_state:

            result = st.session_state["kmeans_result"]

            score = st.session_state["kmeans_score"]

            st.markdown("### Clustering Performance")

            st.metric(
                "How clearly groups separate (silhouette score)",
                "Not available" if score is None else f"{score:.3f}"
            )
            cluster_counts = result["KMeans_Cluster"].value_counts().sort_index()
            show_plain_language_finding(
                "The algorithm created " + str(len(cluster_counts)) + " groups. " +
                "; ".join([f"Group {idx + 1} contains {count} records" for idx, count in cluster_counts.items()]) +
                ". Records in the same group have more similar selected numerical profiles than records in different groups. "
                "The group numbers are labels, not ranks."
            )

            st.markdown("### Which records belong to each group?")

            st.dataframe(
                result[[geo, "KMeans_Cluster"]],
                use_container_width=True,
                hide_index=True
            )

            if {
                "KMeans_PCA1",
                "KMeans_PCA2"
            }.issubset(result.columns):

                fig = px.scatter(
                    result,
                    x="KMeans_PCA1",
                    y="KMeans_PCA2",
                    color="KMeans_Cluster",
                    hover_name=geo,
                    title="K-Means Cluster Visualization (PCA)"
                )

                style_plotly(fig)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.download_button(
                "Download Cluster Results",

                result.to_csv(
                    index=False
                ).encode("utf-8-sig"),

                "kmeans_state_clusters.csv",
                "text/csv"
            )

        st.info(
            "Clusters represent profile similarity. "
            "They are not crime-risk or safety rankings."
        )

    # ========================================================
    # DBSCAN
    # ========================================================

    elif page == "Unusual Data Patterns":

        show_section(
            "DBSCAN Outlier Intelligence",
            "Identify statistical outliers in state/UT crime-category profiles."
        )

        eps = st.slider(
            "Epsilon (standardized distance)",
            0.2,
            5.0,
            2.0,
            0.1
        )

        min_samples = st.slider(
            "Minimum Samples",
            2,
            8,
            3
        )

        if st.button("Find unusual records", type="primary"):

            try:

                result, noise, used = run_dbscan(
                    state_df,
                    features,
                    eps,
                    min_samples
                )

                st.session_state["dbscan_result"] = result
                st.session_state["dbscan_noise"] = noise

            except Exception as e:

                st.error(str(e))

        if "dbscan_result" in st.session_state:

            result = st.session_state["dbscan_result"]

            noise_count = st.session_state["dbscan_noise"]
            st.metric("Records that do not fit a dense group", noise_count)
            total_records = len(result)
            show_plain_language_finding(
                f"Out of {total_records} records, {noise_count} were marked as statistical outliers "
                "under the current settings. This means their selected data profiles did not fit a dense group. "
                "It does not mean those places are dangerous or involved in crime."
            )

            st.markdown("### Group membership")

            st.dataframe(
                result[[geo, "DBSCAN_Cluster"]],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download DBSCAN Results",

                result.to_csv(
                    index=False
                ).encode("utf-8-sig"),

                "dbscan_state_clusters.csv",
                "text/csv"
            )

        st.caption(
            "DBSCAN noise points are statistical outliers under "
            "selected parameters, not evidence of criminality."
        )

    # ========================================================
    # APRIORI
    # ========================================================

    elif page == "Crime Categories Together":

        show_section(
            "Apriori Association Intelligence",
            "Discover co-occurrence patterns between crime categories "
            "across geographical records."
        )

        support = st.slider(
            "Minimum Support",
            0.05,
            0.8,
            0.15,
            0.05
        )

        confidence = st.slider(
            "Minimum Confidence",
            0.1,
            1.0,
            0.5,
            0.05
        )

        st.info(
            "Each state/UT is one transaction. A category is marked "
            "present when its value is at or above that category's "
            "75th percentile across available states/UTs."
        )

        if st.button("Find category combinations", type="primary"):

            try:

                itemsets, rules = run_apriori(
                    state_df,
                    features,
                    support,
                    confidence
                )

                st.session_state["apriori_itemsets"] = itemsets
                st.session_state["apriori_rules"] = rules

            except Exception as e:

                st.error(str(e))

        if "apriori_itemsets" in st.session_state:

            itemsets = st.session_state["apriori_itemsets"]

            st.markdown("### Frequent Itemsets")

            if itemsets.empty:

                st.warning(
                    "No frequent itemsets found. "
                    "Try reducing minimum support."
                )

            else:

                display_items = itemsets.assign(
                    itemsets=lambda x: x["itemsets"].astype(str)
                )

                st.dataframe(
                    display_items,
                    use_container_width=True,
                    hide_index=True
                )

            st.markdown("### Association Rules")

            rules = st.session_state["apriori_rules"]

            if rules.empty:

                st.warning(
                    "No rules found. "
                    "Try lowering support or confidence."
                )

            else:

                show = rules[
                    [
                        "antecedents",
                        "consequents",
                        "support",
                        "confidence",
                        "lift"
                    ]
                ]

                readable_rules = show.copy()
                readable_rules = readable_rules.rename(columns={
                    "antecedents": "Categories commonly present",
                    "consequents": "Other category also present",
                    "support": "How often this combination appears",
                    "confidence": "How often the second appears with the first",
                    "lift": "Strength vs. chance baseline"
                })
                show_plain_language_finding(
                    "The rules below describe combinations that appear together in this dataset. "
                    "For example, a rule means that records meeting the selected high-value threshold "
                    "for the first category also frequently meet it for the second. It does not establish cause and effect."
                )
                st.dataframe(
                    readable_rules,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Association Rules",

                    show.to_csv(
                        index=False
                    ).encode("utf-8-sig"),

                    "apriori_rules.csv",
                    "text/csv"
                )

        st.caption(
            "Associations represent co-occurrence patterns; "
            "they do not establish causation."
        )

    # ========================================================
    # DECISION TREE
    # ========================================================

    elif page == "Explain the Data Patterns":

        show_section(
            "Understand the patterns in the data",
            "See which recorded categories the exploratory model used to separate the available state/UT records."
        )
        add_user_guide(
            "Decision Tree · plain-language view",
            "This tool creates two descriptive groups from the selected crime-category totals, then shows which recorded categories helped the tree separate those groups. It does not predict future crime.",
            ["Choose how detailed the explanation should be", "Run the analysis", "Read the most influential categories", "Open the advanced tree only if you want the technical diagram"],
            "The group label is calculated from the same input data. Treat this as an educational pattern explanation, not a validated prediction or cause-and-effect result."
        )

        depth = st.slider(
            "How detailed should the explanation be?",
            1, 5, 3,
            help="A smaller depth gives a simpler explanation. A larger depth creates more branches and is harder to interpret."
        )

        if st.button("Generate pattern explanation", type="primary"):
            try:
                model, acc, report, tree_text, threshold = run_decision_tree(
                    state_df, features, depth
                )
                st.session_state["tree_result"] = (
                    model, acc, report, tree_text, threshold
                )
            except Exception as e:
                st.error(str(e))

        if "tree_result" in st.session_state:
            model, acc, report, tree_text, threshold = st.session_state["tree_result"]

            st.markdown("### 1. How were the records divided?")
            metric_a, metric_b = st.columns(2)
            metric_a.metric("Middle value of selected category totals", f"{threshold:,.2f}")
            metric_b.metric("Number of decision steps shown", int(getattr(model, "get_depth", lambda: 0)()))
            show_plain_language_finding(
                f"The model uses {threshold:,.2f} as the middle value of the selected category totals. "
                "Records above this value form one descriptive group; records at or below it form the other. "
                "This is a grouping rule for this dataset, not a judgement about crime severity or safety."
            )

            st.markdown("### 2. Which categories influenced the split most?")
            importance = pd.DataFrame({
                "Crime category": [friendly_column_name(c) for c in model.feature_names_in_],
                "Relative importance": model.feature_importances_
            })
            importance = importance[importance["Relative importance"] > 0].sort_values(
                "Relative importance", ascending=False
            ).head(10)
            if importance.empty:
                st.info("The current tree did not use a category to make a split. Try a different tree depth or review the source data.")
            else:
                importance_fig = px.bar(
                    importance.sort_values("Relative importance"),
                    x="Relative importance", y="Crime category", orientation="h",
                    title="Categories used most by the decision tree",
                    labels={"Relative importance": "Relative importance", "Crime category": "Recorded category"}
                )
                style_plotly(importance_fig, height=max(320, 42 * len(importance)))
                st.plotly_chart(importance_fig, use_container_width=True)
                top_category = importance.iloc[0]["Crime category"]
                show_plain_language_finding(
                    f"{top_category} was the most influential category among the features used by this fitted tree. "
                    "Importance indicates how much the model relied on a feature for its splits; it does not show that the category causes another outcome."
                )

            st.markdown("### 3. What do the branches mean?")
            st.write(
                "At each branch, the tree checks whether a recorded category is above or below a threshold. "
                "Following the branches leads to one of the two descriptive groups. The thresholds are specific to this dataset."
            )
            with st.expander("View simplified decision tree diagram"):
                try:
                    import matplotlib.pyplot as plt
                    from sklearn.tree import plot_tree
                    feature_names = [friendly_column_name(c) for c in model.feature_names_in_]
                    fig_tree, ax_tree = plt.subplots(figsize=(16, 7))
                    plot_tree(
                        model, filled=True, rounded=True, fontsize=8, ax=ax_tree,
                        feature_names=feature_names,
                        class_names=["At/below middle", "Above middle"],
                        impurity=False, proportion=True
                    )
                    fig_tree.tight_layout()
                    st.pyplot(fig_tree, use_container_width=True)
                    plt.close(fig_tree)
                except Exception as tree_error:
                    st.warning(f"The diagram could not be displayed: {tree_error}")

            with st.expander("Advanced details · technical decision rules"):
                st.code(tree_text, language="text")
                st.caption("Technical view for students and analysts. The model is exploratory and should not be used to predict crime or rank locations.")

            st.info(
                "Why no accuracy score is highlighted: the target groups are created from the same crime-category values used by the model. "
                "A test score would therefore be misleading as evidence of real-world predictive ability."
            )


# ============================================================
# 4. CITY & COURT ANALYSIS
# ============================================================

elif page == "City & Court Analysis":

    show_section(
        "Explore City, Court, Police & Prison Statistics",
        "Understand selected-city records and related justice-system statistics available in the source library."
    )
    add_user_guide(
        "City & Court Analysis",
        "Choose a topic-specific table and an indicator to explore the figures. These tables may cover different years and reporting units.",
        ["Choose a topic from the friendly dataset list", "Choose the measure you want to explore", "Compare the chart and table", "Check source details before drawing conclusions"]
    )

    city_options = [(n, d, "Original NCRB") for n, d in cleaned.items() if any(
        token in n.lower() for token in ("table_4b", "court", "trial", "table_5b")
    )]
    expanded_city_options = [
        (r["name"], r["data"], r["kind"])
        for r in expanded_records
        if any(token in (r["name"] + " " + r["kind"]).lower()
               for token in ("4b", "court", "trial", "psi", "prison", "adsi", "police"))
        and len(r["data"]) > 0
    ]
    city_options.extend(expanded_city_options)

    if not city_options:
        st.warning("No city, court, police or prison tables were found in the indexed sources.")
    else:
        city_labels = [f"{family} · {friendly_table_name(name, family)}" for name, _, family in city_options]
        chosen_label = st.selectbox("Select source table", city_labels, key="city_court_integrated_source")
        selected_index = city_labels.index(chosen_label)
        name, df, family = city_options[selected_index]
        st.caption(f"{friendly_table_name(name, family)} · {len(df):,} records")
        with st.expander("View the source data table"):
            st.dataframe(df.head(500), use_container_width=True, hide_index=True)
        source_note(name, family)

        geo_col = next((c for token in ("state/ut", "state/ut/cities", "state/ut/city", "state", "district", "city", "category")
                        for c in df.columns if token in str(c).lower()), None)
        numeric_cols = [c for c in numeric_columns(df) if not any(
            token in str(c).lower() for token in ("serial", "sl. no", "s.no", "code")
        )]
        if numeric_cols:
            metric_labels = [friendly_column_name(c) for c in numeric_cols]
            metric_label = st.selectbox("Which measure do you want to compare?", metric_labels, key="city_court_integrated_metric")
            metric = numeric_cols[metric_labels.index(metric_label)]
            plot_data = df.copy()
            if geo_col is None:
                geo_col = "Source record"
                plot_data[geo_col] = [f"Record {i+1}" for i in range(len(plot_data))]
            plot_data[metric] = pd.to_numeric(plot_data[metric], errors="coerce")
            plot_data = plot_data.dropna(subset=[metric]).nlargest(40, metric)
            if not plot_data.empty:
                fig = px.bar(plot_data, x=geo_col, y=metric, title=f"{friendly_column_name(metric)} by reporting unit")
                style_plotly(fig)
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
                show_plain_language_finding(
                    f"The chart compares {metric} across the reporting units listed in this source. "
                    "Use the table and source notes to confirm what each unit represents before comparing places."
                )
                st.download_button(
                    "Download selected source table",
                    df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=name,
                    mime="text/csv",
                    key="download_city_court_integrated"
                )

                if len(numeric_cols) >= 2:
                    st.divider()
                    st.markdown("### Compare two measures")
                    st.caption("Each dot is one record in the selected source table. Only compare measures that refer to compatible reporting units and years.")
                    sx, sy = st.columns(2)
                    with sx:
                        x_metric_label = st.selectbox(
                            "Horizontal axis · measure", metric_labels, index=0, key="city_scatter_x"
                        )
                    with sy:
                        y_default = 1 if len(metric_labels) > 1 else 0
                        y_metric_label = st.selectbox(
                            "Vertical axis · measure", metric_labels, index=y_default, key="city_scatter_y"
                        )
                    x_metric = numeric_cols[metric_labels.index(x_metric_label)]
                    y_metric = numeric_cols[metric_labels.index(y_metric_label)]
                    if x_metric == y_metric:
                        st.info("Choose two different measures to create a scatter chart.")
                    else:
                        relation = df.copy()
                        if geo_col not in relation.columns:
                            relation[geo_col] = [f"Record {i + 1}" for i in range(len(relation))]
                        relation = relation[[geo_col, x_metric, y_metric]].copy()
                        relation[x_metric] = pd.to_numeric(relation[x_metric], errors="coerce")
                        relation[y_metric] = pd.to_numeric(relation[y_metric], errors="coerce")
                        relation = relation.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_metric, y_metric])
                        if len(relation) >= 3:
                            relation_fig = px.scatter(
                                relation, x=x_metric, y=y_metric, hover_name=geo_col,
                                title="Relationship between the selected measures",
                                labels={x_metric: friendly_column_name(x_metric), y_metric: friendly_column_name(y_metric)}
                            )
                            relation_fig.update_traces(marker={"size": 10, "opacity": 0.8})
                            style_plotly(relation_fig, height=430)
                            st.plotly_chart(relation_fig, use_container_width=True)
                            st.caption("A visible relationship is descriptive only. It does not establish cause and effect, and mixed reporting units or years should not be compared.")
                        else:
                            st.info("There are not enough complete records for this two-measure comparison.")
        else:
            st.info("This table has no numeric indicator suitable for a chart; the source records remain available above.")


# ============================================================
# 5. YEAR-WISE TRENDS
# ============================================================

elif page == "Year-wise Trends":

    show_section(
        "How Have the Figures Changed Over Time?",
        "Explore year-by-year changes where the selected source provides comparable annual figures."
    )
    add_user_guide(
        "Year-wise Trends",
        "Select a dataset and an indicator to view how the recorded figure changes over the years available in that source.",
        ["Choose a dataset", "Select a state, category or indicator when asked", "Read the line chart from left to right", "Check the source year and definition"]
    )

    trend_options = [(n, d, "Original NCRB") for n, d in cleaned.items()]
    trend_options.extend((r["name"], r["data"], r["kind"]) for r in expanded_records)
    trend_labels = [f"{family} · {friendly_table_name(name, family)}" for name, _, family in trend_options]

    selected_label = st.selectbox("Select historical source table", trend_labels, key="integrated_trend_source")
    selected_idx = trend_labels.index(selected_label)
    name, df, family = trend_options[selected_idx]
    st.caption(f"{friendly_table_name(name, family)} · {len(df):,} records")
    source_note(name, family)

    # Wide format: columns named as years. Long format: one Year column and
    # one or more numeric indicators. The source's own structure is preserved.
    year_cols = [c for c in df.columns if str(c).strip().isdigit() and 1900 <= int(str(c).strip()) <= 2100]
    year_field = next((c for c in df.columns if str(c).strip().lower() in ("year", "years", "calendar year")), None)
    numeric_cols = [c for c in numeric_columns(df) if not any(
        t in str(c).lower() for t in ("serial", "sl. no", "s.no", "code")
    )]
    geo_col = next((c for token in ("state/ut", "state/ut/cities", "state/ut/city", "state", "district", "city", "category")
                    for c in df.columns if token in str(c).lower()), None)

    if year_cols:
        value_cols = year_cols
        if geo_col:
            geo_values = df[geo_col].dropna().astype(str).unique().tolist()
            selected_geo = st.selectbox("Select state / city / geography", geo_values, key="trend_wide_geo")
            matched = df[df[geo_col].astype(str) == selected_geo]
            row = matched.iloc[0]
            trend = pd.DataFrame({"Year": [int(c) for c in value_cols], "Value": [pd.to_numeric(row[c], errors="coerce") for c in value_cols]})
            title = f"{selected_geo} · {name}"
        else:
            indicator_candidates = [c for c in df.columns if c not in year_cols and c not in ("Sl. No.", "Sl. No")]
            if indicator_candidates:
                indicator_labels = [friendly_column_name(c) for c in indicator_candidates]
                indicator_label = st.selectbox("What information should the trend show?", indicator_labels, key="trend_wide_indicator")
                indicator = indicator_candidates[indicator_labels.index(indicator_label)]
                subset = df[df[indicator].notna()].copy()
                subset[indicator] = subset[indicator].astype(str)
                selected_indicator = st.selectbox("Choose indicator row", subset[indicator].drop_duplicates().tolist(), key="trend_wide_row")
                row = subset[subset[indicator] == selected_indicator].iloc[0]
                trend = pd.DataFrame({"Year": [int(c) for c in value_cols], "Value": [pd.to_numeric(row[c], errors="coerce") for c in value_cols]})
                title = f"{selected_indicator} · {name}"
            else:
                row = df.iloc[0]
                trend = pd.DataFrame({"Year": [int(c) for c in value_cols], "Value": [pd.to_numeric(row[c], errors="coerce") for c in value_cols]})
                title = name
    elif year_field and numeric_cols:
        numeric_labels = [friendly_column_name(c) for c in numeric_cols]
        numeric_label = st.selectbox("What figure do you want to track?", numeric_labels, key="trend_long_indicator")
        indicator = numeric_cols[numeric_labels.index(numeric_label)]
        plot_data = df[[year_field, indicator] + ([geo_col] if geo_col else [])].copy()
        plot_data[year_field] = pd.to_numeric(plot_data[year_field], errors="coerce")
        plot_data[indicator] = pd.to_numeric(plot_data[indicator], errors="coerce")
        if geo_col:
            geos = plot_data[geo_col].dropna().astype(str).unique().tolist()
            if geos:
                selected_geo = st.selectbox("Filter geography", ["All"] + geos, key="trend_long_geo")
                if selected_geo != "All":
                    plot_data = plot_data[plot_data[geo_col].astype(str) == selected_geo]
        trend = plot_data.dropna(subset=[year_field, indicator]).groupby(year_field, as_index=False)[indicator].sum().rename(columns={year_field: "Year", indicator: "Value"}).sort_values("Year")
        title = f"{indicator} · {name}"
    else:
        trend = None
        st.info("This source does not expose a clear annual field. Choose a table with year columns or a Year field to create a trend. The full table is still available below.")

    if trend is not None and not trend.empty:
        trend = trend.dropna(subset=["Value"]).sort_values("Year")
        if not trend.empty:
            fig = px.line(trend, x="Year", y="Value", markers=True, title=title)
            style_plotly(fig)
            st.plotly_chart(fig, use_container_width=True)
            if len(trend) >= 2:
                first_value = float(trend.iloc[0]["Value"])
                last_value = float(trend.iloc[-1]["Value"])
                delta = last_value - first_value
                direction = "increased" if delta > 0 else "decreased" if delta < 0 else "remained unchanged"
                show_plain_language_finding(
                    f"Between {int(trend.iloc[0]['Year'])} and {int(trend.iloc[-1]['Year'])}, "
                    f"the recorded figure {direction} by {abs(delta):,.0f} "
                    f"({first_value:,.0f} to {last_value:,.0f}). This describes the selected source only."
                )
            st.dataframe(trend, use_container_width=True, hide_index=True)
            st.download_button("Download trend data", trend.to_csv(index=False).encode("utf-8-sig"), "integrated_year_trend.csv", "text/csv")
    st.markdown("### Source table preview")
    st.dataframe(df.head(500), use_container_width=True, hide_index=True)
    st.caption("Annual comparisons are descriptive. Similar column names do not guarantee identical definitions across reporting years or source families.")


# ============================================================
# 6. DOWNLOAD REPORTS
# ============================================================

elif page == "Download Reports":

    show_section(
        "Reports & Downloads",
        "Download readable summaries, quality checks and source data for further study."
    )
    add_user_guide(
        "Reports & Downloads",
        "Use this section to save data and supporting reports for assignments, presentations and further analysis.",
        ["Choose the report type", "Download the file", "Keep the source and year with any figures you reuse"]
    )

    quality = make_quality_report(cleaned)

    report_summary = combined_summary.copy()

    st.markdown("### Dataset Summary")

    st.download_button(
        "⬇ Download Dataset Summary CSV",

        report_summary.to_csv(
            index=False
        ).encode("utf-8-sig"),

        "dataset_summary.csv",
        "text/csv"
    )

    st.markdown("### Column Quality Report")

    st.download_button(
        "⬇ Download Column Quality Report CSV",

        quality.to_csv(
            index=False
        ).encode("utf-8-sig"),

        "column_quality_report.csv",
        "text/csv"
    )

    st.markdown("### Cleaned Dataset Files")

    for name, df in cleaned.items():

        with st.expander(f"Download {friendly_table_name(name, 'NCRB')}"):
            st.download_button(
            f"⬇ Download {friendly_table_name(name, 'NCRB')}",

            df.to_csv(
                index=False
            ).encode("utf-8-sig"),

            f"clean_{name}",
            "text/csv",
            key=f"dl_{name}"
        )

    st.markdown("### Expanded source tables")
    if expanded_records:
        expanded_export_labels = [f"{r['kind']} · {friendly_table_name(r['name'], r['kind'])}" for r in expanded_records]
        expanded_export_label = st.selectbox(
            "Choose an expanded table to export",
            expanded_export_labels,
            key="report_expanded_export_choice"
        )
        expanded_export_index = expanded_export_labels.index(expanded_export_label)
        expanded_choice = expanded_records[expanded_export_index]
        st.download_button(
            "Download selected expanded table",
            expanded_choice["data"].to_csv(index=False).encode("utf-8-sig"),
            file_name=expanded_choice["name"],
            mime="text/csv",
            key="report_expanded_export_button"
        )

    st.divider()

    if st.button(
        "Save Cleaned Copies and Reports into Project Folders"
    ):

        save_cleaned_datasets(cleaned)

        (ROOT / "reports").mkdir(
            exist_ok=True
        )

        report_summary.to_csv(
            ROOT / "reports" / "dataset_summary.csv",
            index=False
        )

        quality.to_csv(
            ROOT / "reports" / "column_quality_report.csv",
            index=False
        )

        st.success(
            "Cleaned datasets and reports saved successfully."
        )



# ============================================================
# GLOBAL FOOTER
# ============================================================

render_html("""
<div class="footer-box">

    <strong style="color:#60a5fa;">
        🔎 CRIMESCOPE
    </strong>

    <br>

    Academic data analysis project · NCRB and other listed source datasets

    <br><br>

    Reported counts describe recorded cases and administrative processes.
    They are not a direct measure of actual crime prevalence or individual safety.

</div>
""")