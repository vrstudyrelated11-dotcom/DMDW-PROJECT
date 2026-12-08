# CrimeScope — Crime Pattern Analysis and Data Mining System

A college-level Python + Streamlit project using the nine NCRB Crime in India 2023 CSV tables supplied with this project.

## Project scope

- India-wide state/UT analysis with a Bihar-focused view.
- Selected-city comparisons where the uploaded NCRB table includes cities.
- Special and Local Laws (SLL) crime-category exploration.
- Juvenile, investigation, arrest, chargesheet and court-disposal statistics.
- K-Means, DBSCAN, Apriori and an explicitly exploratory Decision Tree demonstration.
- Year-wise 2021–2023 charts for the two uploaded tables that contain those year columns.

## Important data limitations

1. These uploaded files do **not** provide comprehensive district-level records. Do not claim district-wise analysis.
2. Most tables are 2023 snapshots. The year-wise tables contain 2021, 2022 and 2023 only.
3. Crime counts, persons arrested, persons convicted, cases investigated and cases pending trial are different measures.
4. Raw counts are not population-adjusted crime rates.
5. K-Means/DBSCAN group statistical profiles, not safe/unsafe places.
6. Apriori treats each state/UT as a transaction and marks a category as relatively high at or above its 75th percentile. Rules show co-occurrence, not causation.
7. Decision Tree creates a transparent above-median/below-median profile label from the same feature table. It is an educational classifier demonstration, **not an independent crime prediction model**.
8. Only three annual points are available in the provided year-series tables; do not present a three-point trend as a reliable forecast.
9. Missing values are retained as missing. The project does not silently replace missing percentages with zero.

## Folder structure

```text
CrimeScope/
├── app.py
├── inspect_data.py
├── requirements.txt
├── README.md
├── datasets/
│   ├── raw/          # Original uploaded NCRB CSV files
│   └── processed/    # Cleaned copies created by the inspection script/app
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   └── mining.py
├── models/           # Reserved for future saved models
└── reports/          # Dataset quality reports
```

## Setup on Windows (VS Code / PowerShell)

Open PowerShell in the `CrimeScope` folder.

### 1. Create virtual environment

```powershell
py -m venv .venv
```

### 2. Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run dataset inspection and create processed copies

```powershell
python inspect_data.py
```

This creates:
- `datasets/processed/` cleaned copies of each CSV
- `reports/dataset_summary.csv`
- `reports/column_quality_report.csv`

Cleaning is conservative: it trims whitespace and removes exact duplicate rows, but preserves missing values and original source files.

### 5. Start the dashboard

```powershell
streamlit run app.py
```

Streamlit will print a local address, usually:

```text
http://localhost:8501
```

Open that address in your browser.

## Algorithms included

### K-Means
Uses scaled numeric crime-category features from NCRB Table 5A.3. Choose the number of clusters in the dashboard. Cluster IDs are arbitrary labels.

### DBSCAN
Uses the same standardized feature matrix. Tune `eps` and `min_samples`. Points labelled `-1` are outliers under the selected parameters, not evidence of crime.

### Apriori
Each state/UT is one transaction. For each crime category, a Boolean item is set to true if its count is at or above that category's 75th percentile. Adjust support and confidence in the app.

### Decision Tree
Creates an above-median vs at/below-median profile label based on the sum of selected SLL crime-category values. Because the label is derived from those same features, reported accuracy is only an educational illustration and must not be described as independent predictive accuracy.

## Data sources and attribution

The supplied files are NCRB Crime in India 2023 tables provided by the project owner. Keep the source table numbers and original labels in your academic report. Confirm the applicable NCRB usage/attribution terms before public redistribution.

## Troubleshooting

- **No CSV files found:** ensure all nine CSV files are inside `datasets/raw/`.
- **`streamlit` not recognized:** activate `.venv` and run `python -m streamlit run app.py`.
- **Package install issue:** run `python -m pip install -r requirements.txt`.
- **Apriori shows no rules:** lower minimum support/confidence; a small dataset may not produce many rules.
- **DBSCAN puts most rows into noise:** tune `eps` and `min_samples`; this can happen with small, high-dimensional datasets.
