import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules

def prepare_matrix(df, feature_cols):
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    # Remove all-empty and constant columns; impute remaining missing numeric values with median.
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    if X.shape[1] == 0:
        raise ValueError("No varying numeric crime-category columns were found.")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    return X, Z, scaler

def run_kmeans(df, feature_cols, k=4):
    X, Z, scaler = prepare_matrix(df, feature_cols)
    k = max(2, min(int(k), len(df)-1, len(X.columns)+1))
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(Z)
    out = df.copy()
    out["KMeans_Cluster"] = labels
    score = None
    if len(set(labels)) > 1 and len(set(labels)) < len(labels):
        score = float(silhouette_score(Z, labels))
    return out, score, X.columns.tolist()

def run_dbscan(df, feature_cols, eps=2.0, min_samples=3):
    X, Z, scaler = prepare_matrix(df, feature_cols)
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
    labels = model.fit_predict(Z)
    out = df.copy()
    out["DBSCAN_Cluster"] = labels
    return out, int((labels == -1).sum()), X.columns.tolist()

def run_apriori(df, feature_cols, min_support=0.15, min_confidence=0.5):
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="all")
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    # A category is considered relatively high when it is at or above its 75th percentile.
    # This creates binary transactions for each state/UT; it is a relative threshold, not a legal/absolute threshold.
    binary = pd.DataFrame(index=X.index)
    for col in X.columns:
        threshold = X[col].quantile(0.75)
        binary[col[:80]] = X[col] >= threshold
    binary = binary.loc[:, binary.nunique() > 1]
    if binary.empty:
        return pd.DataFrame(), pd.DataFrame()
    itemsets = apriori(binary, min_support=float(min_support), use_colnames=True)
    if itemsets.empty:
        return itemsets, pd.DataFrame()
    rules = association_rules(itemsets, metric="confidence", min_threshold=float(min_confidence))
    if not rules.empty:
        rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
        rules = rules.sort_values(["lift", "confidence"], ascending=False)
    return itemsets, rules

def run_decision_tree(df, feature_cols, max_depth=3):
    """Exploratory classifier for a transparent, data-derived high/low profile label.
    Label is based on sum of selected crime categories; this is NOT crime prediction.
    """
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    if X.shape[1] < 1 or len(X) < 10:
        raise ValueError("Decision Tree needs at least 10 state/UT rows and one usable feature.")
    totals = X.sum(axis=1)
    threshold = totals.median()
    y = (totals > threshold).astype(int)  # 1 = above-median profile; 0 = at/below median
    if y.nunique() < 2:
        raise ValueError("Could not create two classes from the selected data.")
    # The target is derived from the same features, so accuracy is descriptive/educational only.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(max_depth=int(max_depth), random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    return model, float(accuracy_score(y_test, pred)), report, export_text(model, feature_names=list(X.columns)), threshold

def get_trend_table(df, geo_col):
    years = [c for c in ["2021", "2022", "2023"] if c in df.columns]
    if not years:
        raise ValueError("No 2021–2023 columns found in this table.")
    work = df[[geo_col] + years].copy()
    for c in years:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    return work, years
