"""Jalankan dari folder utama: python tests/smoke_test.py

Pengujian asli dengan artefak lokal, tanpa training ulang atau Base.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from app import (CATEGORICAL, DEMO_CSV, compare_predictions, load_experiment,
                 load_model_artifacts, predict_batch, prepare_edited_input,
                 read_input_csv)
from xai import explain_xgb_row


def main():
    meta, test, validation = load_experiment()
    assert meta["xgboost"]["variant"] == "XGBoost tuned"
    assert len(test.loc[test["Model"] == "XGBoost tuned"]) == 2
    assert len(validation.loc[validation["Model"] == "XGBoost tuned"]) == 1
    base, labels = read_input_csv(DEMO_CSV.encode(), meta["feature_columns"], meta["target"])
    X, y, _ = prepare_edited_input(base, base, labels, meta)
    assert np.array_equal(labels, y)
    edited = base.copy()
    edited.loc[0, "income"] = .65
    X, y, _ = prepare_edited_input(edited, base, labels, meta)
    assert X.iloc[0]["income"] == .65 and y is None
    outputs = {}
    for key in ("fnn", "xgboost"):
        model, processor = load_model_artifacts(key)
        outputs[key] = predict_batch(X, y, key, meta, model, processor)
        assert len(outputs[key]) == len(X)
        assert outputs[key]["fraud_score"].between(0, 1).all()
        assert outputs[key]["prediction"].isin([0, 1]).all()
        np.testing.assert_array_equal(outputs[key]["prediction"].to_numpy(),
            (outputs[key]["fraud_score"] >= float(meta[key]["threshold"])).astype(int).to_numpy())
        if key == "xgboost":
            assert int(model.best_iteration) == int(meta["xgboost"]["best_iteration"])
            assert outputs[key]["model"].eq("XGBoost tuned").all()
        print(f"PASS: {key} inference, {len(X)} rows")
    result = compare_predictions(outputs["fnn"], outputs["xgboost"])
    assert len(result) == len(X)
    model, processor = load_model_artifacts("xgboost")
    for i in (0, len(X) - 1):
        frame, summary = explain_xgb_row(X.iloc[[i]], model, processor, CATEGORICAL,
                                        expected_score=float(result.iloc[i]["XGBoost_score"]))
        assert len(frame) == 31 and set(frame["Fitur"]) == set(meta["feature_columns"])
        assert summary["rounds"] == int(meta["xgboost"]["best_iteration"]) + 1
        assert np.isclose(summary["base_margin"] + frame["SHAP"].sum(),
                          summary["margin"], atol=2e-5)
    print("PASS: TreeSHAP 2 rows, 31 grouped features, score consistency")
    print("PASS: CSV/edited-input validation and model comparison")


if __name__ == "__main__":
    main()
