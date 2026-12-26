"""Uji alur Streamlit dengan model asli (tanpa browser): python tests/ui_smoke_test.py."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from streamlit.testing.v1 import AppTest
from app import DEMO_CSV, load_experiment


def check(at):
    assert not at.exception, at.exception
    assert not at.error, at.error


def main():
    meta, _, _ = load_experiment()
    assert meta["xgboost"]["variant"] == "XGBoost tuned"
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    check(at)
    at.button(key="hero_predict").click().run()
    check(at)
    assert any("XGBoost tuned" in item.value for item in at.markdown)
    key = f"prediction_editor_Edit tabel langsung_{hashlib.sha256(DEMO_CSV.encode()).hexdigest()}_0"
    at.session_state[key] = {"edited_rows": {0: {"income": .65}},
                            "added_rows": [], "deleted_rows": []}
    at.run()
    next(b for b in at.button if b.label == "Bandingkan prediksi").click().run()
    check(at)
    assert len(at.session_state["comparison_result"]["data"]) == 12
    print("PASS: edited input -> FNN & XGBoost actual inference")
    at.button(key="run_local_shap").click().run()
    check(at)
    assert len(at.session_state["local_xai"]["frame"]) == 31
    assert at.session_state["local_xai"]["summary"]["rounds"] == meta["xgboost"]["best_iteration"] + 1
    at.number_input[0].set_value(2).run()
    at.button(key="run_local_shap").click().run()
    check(at)
    assert at.session_state["local_xai"]["token"][1] == 2
    print("PASS: TreeSHAP interactive row selection")
    at.button(key="reset_prediction_editor").click().run()
    check(at)
    assert "comparison_result" not in at.session_state and "local_xai" not in at.session_state
    at.radio(key="prediction_source").set_value("Upload CSV").run()
    check(at)
    at.radio(key="site_navigation").set_value("Metodologi").run()
    check(at)
    at.radio(key="tuning_run").set_value("Pilot (subset)").run()
    check(at)
    at.radio(key="tuning_run").set_value("Training penuh").run()
    check(at)
    at.radio(key="site_navigation").set_value("Perbandingan").run()
    check(at)
    at.radio[1].set_value("Default 0.5").run()
    check(at)
    print("PASS: reset, upload branch, methodology and tuning results, dashboard/threshold")


if __name__ == "__main__":
    main()
