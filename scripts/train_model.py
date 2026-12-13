"""Train the model on your Mac and create the files in model/.

This is the team notebook's code (Sections 3.1-6.4 + the export), unchanged in logic:
  - downloads the Toronto Police bicycle theft CSV (or uses --csv / data/bicycle_thefts.csv)
  - filters 2014-2018, labels RECOVERED=1 / STOLEN=0, cleans features
  - grouped stratified train/test split (random_state=42)
  - compares feature sets, class-imbalance strategies and settings with grouped CV
  - picks the best Logistic Regression and Decision Tree, locks thresholds (max F1 on out-of-fold scores)
  - selects the winner by CV average precision, evaluates on the held-out test set
  - saves model/bicycle_recovery.pkl and model/heldout_samples.json

Usage (from the bike-recovery folder, with .venv active):
    python scripts/train_model.py
    python scripts/train_model.py --csv path/to/bicycle_thefts.csv
"""
import argparse
import hashlib
import json
import pickle
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             make_scorer, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
DATA_DIR = ROOT / "data"
RANDOM_STATE = 42
TEAM_SHA256 = "da5150a85099497be9c1fdb92ad5a369af65ed564d2add487207fa7cd84f9170"
CKAN = "https://ckan0.cf.opendata.inter.prod-toronto.ca"

numeric_all = ["BIKE_COST", "BIKE_SPEED", "OCC_HOUR"]
category_all = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "PREMISES_TYPE",
                "LOCATION_TYPE", "OCC_MONTH", "OCC_DOW", "DIVISION"]
feature_sets = {
    "bicycle_core": ["BIKE_COST", "BIKE_SPEED", "BIKE_TYPE"],
    "bicycle_extended": ["BIKE_COST", "BIKE_SPEED", "BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR"],
    "location": ["PREMISES_TYPE", "LOCATION_TYPE", "DIVISION"],
    "time": ["OCC_HOUR", "OCC_MONTH", "OCC_DOW"],
    "combined_core": ["BIKE_COST", "BIKE_SPEED", "BIKE_TYPE", "PREMISES_TYPE",
                      "LOCATION_TYPE", "DIVISION", "OCC_HOUR", "OCC_MONTH", "OCC_DOW"],
    "combined_all": numeric_all + category_all,
}


def get_csv(path_arg):
    if path_arg:
        return Path(path_arg)
    csv = DATA_DIR / "bicycle_thefts.csv"
    if csv.exists():
        return csv
    print("Downloading the Toronto Police bicycle theft data…")
    url = CKAN + "/api/3/action/package_show?" + urllib.parse.urlencode({"id": "bicycle-thefts"})
    with urllib.request.urlopen(url, timeout=60) as r:
        resources = json.load(r)["result"]["resources"]
    res = next(x for x in resources if x["name"] == "bicycle-thefts - 4326.csv")
    DATA_DIR.mkdir(exist_ok=True)
    with urllib.request.urlopen(res["url"], timeout=300) as r:
        csv.write_bytes(r.read())
    return csv


def clean_features(frame):
    frame = frame.copy()
    for col in category_all:
        if col in frame:
            s = (frame[col].astype("string").str.strip().str.upper()
                 .replace({"": pd.NA, "UK": pd.NA, "UNKNOWN": pd.NA, "UNKNOWN MAKE": pd.NA}))
            frame[col] = s.astype(object).where(s.notna(), np.nan)
    for col in numeric_all:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "BIKE_SPEED" in frame:
        frame.loc[frame.BIKE_SPEED <= 0, "BIKE_SPEED"] = np.nan
    if "BIKE_COST" in frame:
        frame.loc[frame.BIKE_COST < 0, "BIKE_COST"] = np.nan
    if "OCC_HOUR" in frame:
        frame.loc[~frame.OCC_HOUR.between(0, 23), "OCC_HOUR"] = np.nan
    return frame


def build(features, algorithm, balance, setting=None):
    nums = [x for x in features if x in numeric_all]
    cats = [x for x in features if x in category_all]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), nums),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                          ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=20))]), cats),
    ])
    weight = "balanced" if balance == "weighted" else None
    clf = (LogisticRegression(C=float(setting) if setting is not None else 1.0, max_iter=2000,
                              class_weight=weight, random_state=RANDOM_STATE)
           if algorithm == "LR"
           else DecisionTreeClassifier(criterion="entropy",
                                       max_depth=int(setting) if setting is not None else 5,
                                       min_samples_leaf=20, class_weight=weight,
                                       random_state=RANDOM_STATE))
    return ImbPipeline([
        ("preprocess", prep),
        ("sample", RandomOverSampler(random_state=RANDOM_STATE) if balance == "oversample" else "passthrough"),
        ("classifier", clf),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to bicycle_thefts.csv (optional)")
    args = ap.parse_args()

    # 3.1 Load ------------------------------------------------------------------
    csv = get_csv(args.csv)
    sha = hashlib.sha256(csv.read_bytes()).hexdigest()
    print("Data snapshot SHA256:", sha)
    if sha != TEAM_SHA256:
        print("  NOTE: different from the team's snapshot, so numbers may differ slightly from the report.")
    bikes = pd.read_csv(csv)
    bikes.columns = bikes.columns.str.strip().str.upper()

    # Filter 2014-2018 and label ------------------------------------------------
    year = pd.to_numeric(bikes["OCC_YEAR"], errors="coerce")
    project = bikes.loc[year.between(2014, 2018)].copy()
    status = project["STATUS"].astype("string").str.strip().str.upper().replace("", pd.NA)
    recovered = status.map({"RECOVERED": 1, "STOLEN": 0})
    known = recovered.notna()
    labeled = project.loc[known].copy()
    labeled["recovered"] = recovered.loc[known].astype(int)
    print(f"Records 2014-2018: {len(project)} | labeled: {len(labeled)} | recovered: {labeled.recovered.sum()}")

    # 5.1 Clean -----------------------------------------------------------------
    clean_df = clean_features(labeled.drop_duplicates())

    # 5.2 Grouped stratified split ----------------------------------------------
    assert clean_df.EVENT_UNIQUE_ID.notna().all()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr, te = next(outer.split(clean_df, clean_df.recovered, clean_df.EVENT_UNIQUE_ID))
    train_df, test_df = clean_df.iloc[tr].copy(), clean_df.iloc[te].copy()
    assert not set(train_df.EVENT_UNIQUE_ID) & set(test_df.EVENT_UNIQUE_ID)
    y_train, y_test, g_train = train_df.recovered, test_df.recovered, train_df.EVENT_UNIQUE_ID
    print(f"Train {len(train_df)} ({y_train.sum()} recovered) | Test {len(test_df)} ({y_test.sum()} recovered)")

    # 6.1 Controlled experiments ------------------------------------------------
    cv = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
              .split(train_df, y_train, g_train))
    scoring = {"AP": "average_precision", "ROC_AUC": "roc_auc", "accuracy": "accuracy",
               "precision": make_scorer(precision_score, zero_division=0),
               "recall": make_scorer(recall_score, zero_division=0),
               "F1": make_scorer(f1_score, zero_division=0)}
    rows = []

    def experiment(alg, block, balance, setting, stage):
        features = feature_sets[block]
        result = cross_validate(build(features, alg, balance, setting), train_df[features], y_train,
                                cv=cv, scoring=scoring, error_score="raise", n_jobs=1)
        row = {"stage": stage, "algorithm": alg, "block": block, "balance": balance, "setting": setting}
        row.update({k: result["test_" + k].mean() for k in scoring})
        rows.append(row)

    print("Running cross-validation experiments (about a minute)…")
    for alg in ["LR", "DT"]:
        for block in feature_sets:
            experiment(alg, block, "weighted", 1 if alg == "LR" else 5, "features")
    feature_results = pd.DataFrame(rows)
    for alg in ["LR", "DT"]:
        block = feature_results.query("algorithm == @alg").sort_values("AP", ascending=False).iloc[0].block
        for balance in ["none", "weighted", "oversample"]:
            for setting in ([.1, 1, 10] if alg == "LR" else [3, 5, 8]):
                experiment(alg, block, balance, setting, "tuning")
    results = pd.DataFrame(rows)

    # 6.2 Finalists and thresholds ----------------------------------------------
    finalists, thresholds, configs = {}, {}, {}
    for alg in ["LR", "DT"]:
        best = results.query("algorithm == @alg").sort_values("AP", ascending=False).iloc[0]
        features = feature_sets[best.block]
        setting = int(best.setting) if alg == "DT" else float(best.setting)
        est = build(features, alg, best.balance, setting)
        oof = cross_val_predict(est, train_df[features], y_train, cv=cv, method="predict_proba")[:, 1]
        precision, recall, cutoffs = precision_recall_curve(y_train, oof)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        thresholds[alg] = float(cutoffs[np.argmax(f1)])
        finalists[alg] = est.fit(train_df[features], y_train)
        configs[alg] = best.to_dict()
        print(f"{alg}: {best.block}, {best.balance}, setting={best.setting}, CV AP={best.AP:.4f}, "
              f"threshold={thresholds[alg]:.4f}")
    winner = max(configs, key=lambda k: configs[k]["AP"])
    print("Selected model:", "Decision Tree" if winner == "DT" else "Logistic Regression")

    # 6.4 Held-out evaluation (same as the notebook) ----------------------------
    features = feature_sets[configs[winner]["block"]]
    scores = finalists[winner].predict_proba(test_df[features])[:, 1]
    pred = (scores >= thresholds[winner]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    print(f"Held-out test: TN={tn} FP={fp} FN={fn} TP={tp} | AP={average_precision_score(y_test, scores):.4f} "
          f"ROC AUC={roc_auc_score(y_test, scores):.4f} F1={f1_score(y_test, pred, zero_division=0):.4f}")
    print("Report (Decision Tree, locked):  TN=3391 FP=140 FN=40 TP=8 | AP=0.0749 ROC AUC=0.6544 F1=0.0816")

    # Export ----------------------------------------------------------------------
    MODEL_DIR.mkdir(exist_ok=True)
    cats = [x for x in features if x in category_all]
    artifact = {"model": finalists[winner], "features": features, "threshold": thresholds[winner],
                "options": {k: sorted(set(train_df[k].dropna())) for k in cats}}
    with open(MODEL_DIR / "bicycle_recovery.pkl", "wb") as f:
        pickle.dump(artifact, f)
    test_df[features + ["recovered"]].to_json(MODEL_DIR / "heldout_samples.json", orient="records")
    print("Saved model/bicycle_recovery.pkl and model/heldout_samples.json")


if __name__ == "__main__":
    main()
