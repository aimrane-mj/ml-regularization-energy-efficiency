from pathlib import Path
import json
import math

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_documented_dataset_audit_matches_source():
    audit = json.loads(
        (ROOT / "outputs" / "data_audit.json").read_text(encoding="utf-8")
    )
    assert audit["rows"] == 200
    assert audit["columns_including_target"] == 24
    assert audit["features"] == 23
    assert audit["noise_features"] == 10


def test_public_app_does_not_require_raw_dataset():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "efficacite_energetique_Dataset.csv" not in app
    assert 'tables["data_audit"]' in app


def test_saved_model_predicts_finite_value():
    meta = json.loads((ROOT / "models" / "deployment_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "models" / "energy_efficiency_lasso.joblib")
    row = {
        "Wall_Area": 350.0,
        "Roof_Area": 210.0,
        "Window_Area": 45.0,
        "Overall_Height": 4.0,
        "Outdoor_Temperature": 15.0,
        "Humidity": 55.0,
        "Orientation_East": 1,
        "Orientation_North": 0,
        "Orientation_South": 0,
        "Orientation_West": 0,
        "Glazing_Type_Type_A": 1,
        "Glazing_Type_Type_B": 0,
        "Glazing_Type_Type_C": 0,
    }
    X = pd.DataFrame([row])[meta["features"]]
    pred = float(model.predict(X)[0])
    assert math.isfinite(pred)
    assert 80 < pred < 230


def test_best_holdout_result_is_supported_by_saved_output():
    results = pd.read_csv(ROOT / "outputs" / "holdout_results.csv").sort_values("test_rmse")
    best = results.iloc[0]
    assert best["model"] == "ElasticNet"
    assert best["test_rmse"] < 6.0
    assert best["test_r2"] > 0.87


def test_repeated_cv_supports_regularized_linear_models():
    cv = pd.read_csv(ROOT / "outputs" / "repeated_cv_results.csv").sort_values("cv_test_rmse_mean")
    assert cv.iloc[0]["model"] in {"Lasso (L1)", "ElasticNet"}
    assert cv.iloc[0]["cv_test_r2_mean"] > 0.90


def test_noise_ablation_does_not_improve_saved_deployment_result():
    ab = pd.read_csv(ROOT / "outputs" / "feature_ablation_results.csv")
    clean = ab.loc[ab["feature_set"] == "Interpretable features only"].iloc[0]
    noisy = ab.loc[ab["feature_set"].str.contains("synthetic noise")].iloc[0]
    assert clean["test_rmse"] <= noisy["test_rmse"]
    assert clean["test_r2"] >= noisy["test_r2"]


def test_visible_ui_has_author_and_no_portfolio_template_language():
    app = (ROOT / "app.py").read_text(encoding="utf-8").lower()
    assert "aimrane mejhoudi" in app
    forbidden = ["portfolio edition", "portfolio study", "portfolio build", "portfolio v2"]
    assert not any(term in app for term in forbidden)
