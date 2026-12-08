from src.data_utils import load_all_datasets, inspect_datasets, clean_datasets, save_cleaned_datasets, make_quality_report, REPORT_DIR

def main():
    data = load_all_datasets()
    if not data:
        print("No CSV files found in datasets/raw/. Copy the nine NCRB CSV files there.")
        return
    summary = inspect_datasets(data)
    print("\\nDATASET SUMMARY\\n")
    print(summary.to_string(index=False))
    cleaned = clean_datasets(data)
    save_cleaned_datasets(cleaned)
    quality = make_quality_report(cleaned)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORT_DIR / "dataset_summary.csv", index=False)
    quality.to_csv(REPORT_DIR / "column_quality_report.csv", index=False)
    print(f"\\nSaved cleaned copies to: {next(iter(cleaned.values(), None)) if False else 'datasets/processed/'}")
    print("Saved reports/dataset_summary.csv and reports/column_quality_report.csv")
    print("Note: Missing values are retained as missing; no zeros are fabricated.")

if __name__ == "__main__":
    main()
