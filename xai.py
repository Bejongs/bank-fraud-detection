"""TreeSHAP lokal XGBoost untuk demonstrasi akademik BAF.

Kontribusi dihitung pada raw margin log-odds, bukan probabilitas persen.
Kategori hasil one-hot dijumlahkan kembali ke fitur asal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mapped_feature_names(processor, categorical: set[str]) -> list[str]:
    original = list(processor.feature_names_in_)
    mapped = []
    for transformed in processor.get_feature_names_out():
        name = str(transformed).split("__", 1)[-1]
        if name in original:
            mapped.append(name)
            continue
        matches = [c for c in categorical if c in original and name.startswith(c + "_")]
        if not matches:
            raise ValueError(f"Fitur hasil preprocessing tidak dikenali: {name}")
        mapped.append(max(matches, key=len))
    return mapped


def sigmoid(margin: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(margin, -700.0, 700.0))))


def explain_xgb_row(features: pd.DataFrame, classifier, processor,
                    categorical: set[str], expected_score: float | None = None):
    """Gunakan TreeSHAP eksak dari pohon yang sama dengan predict_proba.

    Kembalikan 31 kontribusi teragregasi, base margin, raw margin, serta skor.
    Fungsi menolak penjelasan yang tidak konsisten dengan prediksi aktual.
    """
    from xgboost import DMatrix

    if len(features) != 1:
        raise ValueError("TreeSHAP lokal hanya menerima satu baris.")
    originals = list(processor.feature_names_in_)
    if list(features.columns) != originals:
        raise ValueError("Urutan fitur berbeda dengan preprocessor terlatih.")
    transformed = processor.transform(features).astype(np.float32, copy=False)
    mapped = mapped_feature_names(processor, categorical)
    booster = classifier.get_booster()
    if transformed.shape[1] != len(mapped) or len(mapped) != booster.num_features():
        raise ValueError("Dimensi fitur dan model tidak sama.")

    # XGBClassifier.predict_proba menggunakan best_iteration saat early stopping.
    # Booster.predict secara default menggunakan semua pohon, jadi batas yang
    # sama wajib ditetapkan secara eksplisit agar penjelasan tepat.
    best = booster.attr("best_iteration")
    iteration_range = (0, int(best) + 1) if best is not None else (0, 0)
    dmatrix = DMatrix(transformed)
    phi = np.asarray(booster.predict(
        dmatrix, pred_contribs=True, approx_contribs=False,
        iteration_range=iteration_range,
    ), dtype=float)
    if phi.shape != (1, len(mapped) + 1) or not np.isfinite(phi).all():
        raise ValueError("Keluaran TreeSHAP bukan matriks kontribusi biner yang valid.")
    margin = float(booster.predict(
        dmatrix, output_margin=True, iteration_range=iteration_range
    )[0])
    base = float(phi[0, -1])

    contribution = dict.fromkeys(originals, 0.0)
    for feature, value in zip(mapped, phi[0, :-1]):
        contribution[feature] += float(value)
    total = float(sum(contribution.values()))
    if not np.isclose(base + total, margin, rtol=1e-5, atol=2e-5):
        raise ValueError("Jumlah kontribusi TreeSHAP tidak cocok dengan raw margin.")

    score = sigmoid(margin)
    classifier_score = float(classifier.predict_proba(transformed)[0, 1])
    if not np.isclose(score, classifier_score, rtol=1e-5, atol=2e-6):
        raise ValueError("Skor TreeSHAP berbeda dari prediksi classifier.")
    if expected_score is not None and not np.isclose(
        score, expected_score, rtol=1e-5, atol=2e-6
    ):
        raise ValueError("Penjelasan tidak cocok dengan skor dari hasil prediksi terakhir.")

    def formatted(value):
        if pd.isna(value):
            return "Kosong"
        if isinstance(value, (int, float, np.number)):
            return f"{value:.7g}"
        return str(value)

    frame = pd.DataFrame({
        "Fitur": originals,
        "Nilai input": [formatted(features.iloc[0][name]) for name in originals],
        "SHAP": [contribution[name] for name in originals],
    })
    frame["Arah"] = np.select(
        [frame["SHAP"] > 0, frame["SHAP"] < 0],
        ["Mendorong skor fraud", "Menurunkan skor fraud"], default="Netral"
    )
    frame["Absolut"] = frame["SHAP"].abs()
    frame = frame.sort_values("Absolut", ascending=False, kind="stable").reset_index(drop=True)
    summary = {
        "base_margin": base,
        "base_score": sigmoid(base),
        "sum_shap": total,
        "margin": margin,
        "score": score,
        "rounds": (int(best) + 1) if best is not None else booster.num_boosted_rounds(),
    }
    return frame, summary
