"""Latih dan ekspor model XGBoost kandidat hyperparameter terbaik.

Model FNN serta empat hasil eksperimen historis tidak diubah. Script memuat
pemilihan kandidat dari tuning_full, membangun ulang split 70/10/20 dan
preprocessor, melatih kandidat terbaik, menentukan threshold dari validation,
lalu menambahkan dua baris evaluasi aktual untuk XGBoost tuned.

Default menulis direktori BARU artifacts_tuned. Tidak menimpa artifacts.
Contoh: python Kode/train_tuned_xgboost.py --data Kode/Base.csv
Setelah verifikasi, backup artifacts lama lalu ganti seluruh folder tersebut
dengan artifacts_tuned (jangan mencampur file antar-run).
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from tuning_xgboost import choose_threshold, SEED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VARIANT = "XGBoost tuned"


def test_metrics(y, scores, threshold, mode):
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "Model": VARIANT, "Threshold mode": mode, "Threshold": float(threshold),
        "Accuracy": accuracy_score(y, predictions),
        "Balanced Accuracy": balanced_accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "F1-score": f1_score(y, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y, scores), "AP": average_precision_score(y, scores),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def train_and_export(data_path: Path, source: Path, out: Path, jobs: int = 4):
    data_path = data_path.resolve()
    source, out = source.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError("Folder output harus baru; gunakan nama lain agar model lama aman.")
    if source == out:
        raise ValueError("Folder output tidak boleh sama dengan sumber artefak.")
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    columns, target = meta["feature_columns"], meta["target"]
    previous_tests = pd.read_csv(source / "test_results.csv")
    previous_validation = pd.read_csv(source / "validation_results.csv")
    previous_tests = previous_tests.loc[previous_tests["Model"] != VARIANT]
    previous_validation = previous_validation.loc[previous_validation["Model"] != VARIANT]
    candidates = pd.read_csv(HERE / "tuning_full" / "validation_candidates.csv")
    reference_config = json.loads((HERE / "tuning_full" / "run_config.json").read_text())
    if reference_config["subset_experiment"]:
        raise ValueError("Pemilihan harus berdasarkan hasil tuning training penuh, bukan pilot.")
    best = candidates.sort_values("AP validation", ascending=False).iloc[0]
    params = {"max_depth": int(best["max_depth"]),
              "learning_rate": float(best["learning_rate"]),
              "min_child_weight": int(best["min_child_weight"]),
              "reg_lambda": float(best["reg_lambda"])}
    reference_test = pd.read_csv(HERE / "tuning_full" / "selected_test_metrics.csv").iloc[0]
    if str(reference_test["Candidate"]) != str(best["Candidate"]):
        raise ValueError("Hasil kandidat dan hasil test referensi tidak cocok.")

    with data_path.open("rb") as handle:
        dataset_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if reference_config.get("dataset_sha256") not in (None, dataset_sha256):
        raise ValueError("Hash dataset berbeda; gunakan Base.csv asli yang dipakai eksperimen tuning.")
    df = pd.read_csv(data_path)
    if set(df.columns) != set(columns) | {target} or len(df) != int(reference_config["dataset_rows"]):
        raise ValueError("Gunakan Base.csv asli penelitian BAF dengan jumlah dan skema yang sama.")
    if df[target].isna().any() or set(df[target].unique()) != {0, 1}:
        raise ValueError("Target harus 0/1 dan memuat dua kelas.")
    X, y = df[columns], df[target]
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=.125, stratify=y_dev, random_state=SEED)
    if [len(X_train), len(X_val), len(X_test)] != [700000, 100000, 200000]:
        raise ValueError("Ukuran split tidak cocok dengan eksperimen utama.")
    numeric = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X_train if c not in numeric]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32))
        ]), categorical)
    ])
    train = prep.fit_transform(X_train).astype(np.float32, copy=False)
    val = prep.transform(X_val).astype(np.float32, copy=False)
    print(f"Selected: {best['Candidate']} | {params}", flush=True)
    print(f"Train {len(train):,}, validation {len(val):,}, test {len(X_test):,}", flush=True)
    model = XGBClassifier(
        **params, n_estimators=int(reference_config["max_estimators"]),
        subsample=.8, colsample_bytree=.8, scale_pos_weight=1.0,
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
        early_stopping_rounds=25, random_state=SEED, n_jobs=jobs)
    model.fit(train, y_train, eval_set=[(val, y_val)], verbose=50)

    # Validation menentukan threshold; evaluasi test baru dilakukan setelah dikunci.
    scores_val = model.predict_proba(val)[:, 1]
    threshold, f1_best = choose_threshold(y_val, scores_val)
    ap_val = float(average_precision_score(y_val, scores_val))
    validation_row = {
        "Model": VARIANT, "Threshold optimal": threshold,
        "F1 validation @ 0.5": f1_score(y_val, scores_val >= .5, zero_division=0),
        "F1 validation @ optimal": f1_best, "AP validation": ap_val}
    test = prep.transform(X_test).astype(np.float32, copy=False)
    test_scores = model.predict_proba(test)[:, 1]
    records = [test_metrics(y_test, test_scores, .5, "Default 0.5"),
               test_metrics(y_test, test_scores, threshold, "Tuned validation")]
    reproduced = bool(np.isclose(ap_val, float(best["AP validation"]), atol=1e-7, rtol=0)
                    and np.isclose(threshold, float(best["Threshold validation"]), atol=1e-7, rtol=0)
                    and int(model.best_iteration) == int(best["best_iteration"])
                    and all(int(records[1][k]) == int(reference_test[k]) for k in ("TN","FP","FN","TP"))
                    and all(np.isclose(float(records[1][k]), float(reference_test[k]), atol=1e-7, rtol=0)
                            for k in ("Accuracy","Balanced Accuracy","Precision","Recall","F1-score","ROC-AUC","AP")))
    full_test = pd.concat([previous_tests, pd.DataFrame(records)], ignore_index=True)
    full_validation = pd.concat([previous_validation, pd.DataFrame([validation_row])], ignore_index=True)

    # Pilih di antara dua artefak aktif; hasil historis tetap tersedia untuk perbandingan.
    fnn_variant = meta["fnn"]["variant"]
    fnn_ap = float(full_validation.loc[full_validation["Model"] == fnn_variant, "AP validation"].iloc[0])
    meta["recommended_model"] = VARIANT if ap_val >= fnn_ap else fnn_variant
    meta["selection_metric"] = "Average Precision validation (dua model aktif)"
    meta["xgboost"] = {
        "variant": VARIANT, "threshold": float(threshold),
        "source_candidate": str(best["Candidate"]),
        "best_iteration": int(model.best_iteration),
        "validation_ap": ap_val, "hyperparameters": {
            **params, "n_estimators": int(reference_config["max_estimators"]),
            "subsample": .8, "colsample_bytree": .8, "scale_pos_weight": 1.0,
            "early_stopping_rounds": 25,
        },
        "training_rows": len(X_train), "validation_rows": len(X_val), "testing_rows": len(X_test),
        "reference_tuning_reproduced": reproduced,
        "library_versions": {n: version(n) for n in ("numpy","pandas","scikit-learn","xgboost")},
        "selection_source": "Kode/tuning_full/validation_candidates.csv",
        "dataset_sha256": dataset_sha256,
    }

    # Ekspor semua tujuh artefak sebagai satu set, tidak mengganti folder sumber.
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="uap_tuned_", dir=out.parent))
    try:
        for name in ("fnn.keras", "preprocessor_fnn.joblib"):
            shutil.copy2(source / name, temp / name)
        model.save_model(str(temp / "xgboost.json"))
        joblib.dump(prep, temp / "preprocessor_xgb.joblib")
        full_test.to_csv(temp / "test_results.csv", index=False)
        full_validation.to_csv(temp / "validation_results.csv", index=False)
        (temp / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        # Pastikan model yang dibaca ulang memiliki skor yang sama.
        loaded = XGBClassifier()
        loaded.load_model(str(temp / "xgboost.json"))
        test_reload = joblib.load(temp / "preprocessor_xgb.joblib").transform(X_test.iloc[:100]).astype(np.float32)
        np.testing.assert_allclose(loaded.predict_proba(test_reload)[:, 1], test_scores[:100], rtol=1e-6, atol=1e-7)
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"AP validation {ap_val:.8f} | threshold {threshold:.8f} | best iteration {model.best_iteration}", flush=True)
    print(f"Reproduced prior full tuning: {reproduced}", flush=True)
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    print(f"Exported {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "Base.csv")
    parser.add_argument("--source-artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts_tuned")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs >= 1")
    train_and_export(args.data, args.source_artifacts, args.output, args.jobs)


if __name__ == "__main__":
    main()
