"""Eksperimen opsional hyperparameter XGBoost dengan validation terpisah.

Contoh:
  python Kode/tuning_xgboost.py --train-rows 100000 --max-estimators 150
  python Kode/tuning_xgboost.py

Default: semua 700.000 data training, validation 100.000, test 200.000.
Mode --train-rows N adalah eksperimen subset, bukan pengganti eksperimen penuh.
Tidak mengubah model, preprocessor, atau metrik yang dipakai app.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             precision_recall_curve, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

SEED = 42
HERE = Path(__file__).resolve().parent
TARGET = "fraud_bool"

# Grid terbatas, dengan tiga vektor hyperparameter yang ditentukan sebelum test.
CANDIDATES = [
    {"name": "Baseline config", "max_depth": 6, "learning_rate": 0.05,
     "min_child_weight": 1, "reg_lambda": 1.0},
    {"name": "Shallower + regularization", "max_depth": 4, "learning_rate": 0.07,
     "min_child_weight": 3, "reg_lambda": 2.0},
    {"name": "Deeper + regularization", "max_depth": 8, "learning_rate": 0.035,
     "min_child_weight": 3, "reg_lambda": 3.0},
]


def choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   where=denominator > 0, out=np.zeros_like(thresholds, dtype=float))
    index = int(np.argmax(f1))
    return float(thresholds[index]), float(f1[index])


def run(data_path: Path, output: Path, train_rows: int, max_estimators: int, jobs: int):
    df = pd.read_csv(data_path)
    if TARGET not in df:
        raise ValueError("Kolom fraud_bool tidak ditemukan.")
    expected = json.loads((HERE.parent / "artifacts" / "metadata.json").read_text())["feature_columns"]
    if set(df.columns) != set(expected) | {TARGET}:
        raise ValueError("Gunakan Base.csv dengan 31 fitur seperti penelitian utama.")
    X, y = df[expected], df[TARGET]
    if y.isna().any() or not set(y.unique()) == {0, 1}:
        raise ValueError("Target harus berisi dua kelas 0 dan 1.")

    # Pembagian sama dengan notebook final; test tidak dipakai saat tuning.
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=.125, stratify=y_dev, random_state=SEED
    )
    full_train_size = len(X_train)
    if 0 < train_rows < len(X_train):
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=train_rows, stratify=y_train, random_state=SEED
        )
    numeric = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X_train if c not in numeric]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), categorical),
    ])
    train = prep.fit_transform(X_train).astype(np.float32, copy=False)
    val = prep.transform(X_val).astype(np.float32, copy=False)
    rows = []
    best = None
    best_ap = -np.inf
    best_threshold = None
    best_config = None
    print(f"Training {len(train):,} | validation {len(val):,} | test {len(X_test):,}", flush=True)
    for candidate in CANDIDATES:
        params = {k: v for k, v in candidate.items() if k != "name"}
        model = XGBClassifier(
            **params, n_estimators=max_estimators, subsample=.8,
            colsample_bytree=.8, scale_pos_weight=1.0, objective="binary:logistic",
            eval_metric="aucpr", tree_method="hist", early_stopping_rounds=25,
            random_state=SEED, n_jobs=jobs,
        )
        model.fit(train, y_train, eval_set=[(val, y_val)], verbose=False)
        scores = model.predict_proba(val)[:, 1]
        ap = float(average_precision_score(y_val, scores))
        threshold, best_f1 = choose_threshold(y_val, scores)
        rows.append({"Candidate": candidate["name"], **params,
                     "best_iteration": int(model.best_iteration), "AP validation": ap,
                     "F1 validation": best_f1, "Threshold validation": threshold})
        print(f"{candidate['name']}: AP validation = {ap:.5f}, F1 = {best_f1:.5f}", flush=True)
        if ap > best_ap:
            best, best_ap, best_threshold, best_config = model, ap, threshold, candidate
    # Kunci model dan threshold setelah validation. Test hanya dibaca sekarang.
    test = prep.transform(X_test).astype(np.float32, copy=False)
    scores = best.predict_proba(test)[:, 1]
    predicted = (scores >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    result = {
        "Candidate": best_config["name"], "Threshold": best_threshold,
        "Accuracy": accuracy_score(y_test, predicted),
        "Balanced Accuracy": balanced_accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted, zero_division=0),
        "F1-score": f1_score(y_test, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, scores), "AP": average_precision_score(y_test, scores),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("AP validation", ascending=False).to_csv(
        output / "validation_candidates.csv", index=False
    )
    pd.DataFrame([result]).to_csv(output / "selected_test_metrics.csv", index=False)
    with data_path.open("rb") as handle:
        dataset_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    config = {
        "dataset_sha256": dataset_sha256,
        "dataset": data_path.name, "dataset_rows": len(df), "seed": SEED,
        "training_rows": len(train), "full_training_rows": full_train_size,
        "validation_rows": len(val), "testing_rows": len(test),
        "subset_experiment": len(train) != full_train_size, "max_estimators": max_estimators,
        "selection": "AP validation", "threshold_selection": "F1 validation",
        "note": "Eksperimen tambahan; tidak mengganti model atau metrik deployment.",
        "library_versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost")},
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(pd.DataFrame([result]).to_string(index=False))
    print(f"Hasil tersimpan di {output}. Artefak utama tidak diubah.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "Base.csv")
    parser.add_argument("--output", type=Path, default=HERE / "tuning_results")
    parser.add_argument("--train-rows", type=int, default=0, help="0 = semua data training")
    parser.add_argument("--max-estimators", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.train_rows < 0 or args.max_estimators < 2 or args.jobs < 1:
        parser.error("train-rows >= 0; max-estimators >= 2; jobs >= 1")
    run(args.data, args.output, args.train_rows, args.max_estimators, args.jobs)


if __name__ == "__main__":
    main()
