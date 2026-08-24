from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedKFold, cross_validate, train_test_split, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "efficacite_energetique_Dataset.csv"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
MODELS = ROOT / "models"
TARGET = "Energy_Efficiency_Rating"
RANDOM_STATE = 42

OUTPUTS.mkdir(exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)


def make_scaled_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def metrics_row(name, estimator, X_train, X_test, y_train, y_test):
    train_pred = estimator.predict(X_train)
    test_pred = estimator.predict(X_test)
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    return {
        "model": name,
        "train_mae": mean_absolute_error(y_train, train_pred),
        "test_mae": mean_absolute_error(y_test, test_pred),
        "train_rmse": np.sqrt(train_mse),
        "test_rmse": np.sqrt(test_mse),
        "train_mse": train_mse,
        "test_mse": test_mse,
        "train_r2": r2_score(y_train, train_pred),
        "test_r2": r2_score(y_test, test_pred),
        "r2_gap": r2_score(y_train, train_pred) - r2_score(y_test, test_pred),
    }


def fit_regression_models(X_train, y_train):
    cv = RepeatedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)

    specs = {
        "Linear Regression": (
            make_scaled_pipeline(LinearRegression()),
            None,
        ),
        "Ridge (L2)": (
            make_scaled_pipeline(Ridge()),
            {"model__alpha": np.logspace(-3, 3, 25)},
        ),
        "Lasso (L1)": (
            make_scaled_pipeline(Lasso(max_iter=30000)),
            {"model__alpha": np.logspace(-3, 1, 25)},
        ),
        "ElasticNet": (
            make_scaled_pipeline(ElasticNet(max_iter=30000)),
            {
                "model__alpha": np.logspace(-3, 1, 12),
                "model__l1_ratio": [0.2, 0.5, 0.8, 0.95, 1.0],
            },
        ),
        "Decision Tree (regularized)": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
            ]),
            {
                "model__max_depth": [3, 4, 5, 6, 8],
                "model__min_samples_leaf": [1, 2, 4, 6],
                "model__ccp_alpha": [0.0, 0.01],
            },
        ),
    }

    fitted = {}
    tuning = {}
    for name, (pipe, grid) in specs.items():
        if grid is None:
            estimator = pipe.fit(X_train, y_train)
            tuning[name] = {}
        else:
            search = GridSearchCV(
                pipe,
                grid,
                cv=5,
                scoring="neg_mean_squared_error",
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            estimator = search.best_estimator_
            tuning[name] = search.best_params_
        fitted[name] = estimator

    # A non-regularization ensemble benchmark for context.
    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ]).fit(X_train, y_train)
    fitted["Random Forest (benchmark)"] = rf
    tuning["Random Forest (benchmark)"] = {
        "model__max_depth": 6,
        "model__min_samples_leaf": 2,
        "model__n_estimators": 250,
    }
    return fitted, tuning


def repeated_cv_summary(fitted, X, y):
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    rows = []
    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "r2": "r2",
    }
    for name, est in fitted.items():
        scores = cross_validate(
            clone(est), X, y, cv=cv, scoring=scoring,
            return_train_score=True, n_jobs=1,
        )
        test_rmse = np.sqrt(-scores["test_mse"])
        rows.append({
            "model": name,
            "cv_test_mae_mean": (-scores["test_mae"]).mean(),
            "cv_test_mae_std": (-scores["test_mae"]).std(),
            "cv_test_rmse_mean": test_rmse.mean(),
            "cv_test_rmse_std": test_rmse.std(),
            "cv_test_r2_mean": scores["test_r2"].mean(),
            "cv_test_r2_std": scores["test_r2"].std(),
            "cv_train_r2_mean": scores["train_r2"].mean(),
            "cv_r2_gap": scores["train_r2"].mean() - scores["test_r2"].mean(),
        })
    return pd.DataFrame(rows).sort_values("cv_test_rmse_mean")


def lasso_feature_stability(X, y, alpha, n_boot=120):
    rng = np.random.default_rng(RANDOM_STATE)
    selected = np.zeros((n_boot, X.shape[1]), dtype=int)
    coefficients = np.zeros((n_boot, X.shape[1]), dtype=float)

    for i in range(n_boot):
        idx = rng.choice(len(X), size=len(X), replace=True)
        Xb = X.iloc[idx]
        yb = y.iloc[idx]
        pipe = make_scaled_pipeline(Lasso(alpha=alpha, max_iter=30000))
        pipe.fit(Xb, yb)
        coef = pipe.named_steps["model"].coef_
        selected[i] = (np.abs(coef) > 1e-10).astype(int)
        coefficients[i] = coef

    out = pd.DataFrame({
        "feature": X.columns,
        "selection_frequency": selected.mean(axis=0),
        "mean_coefficient": coefficients.mean(axis=0),
        "mean_abs_coefficient": np.abs(coefficients).mean(axis=0),
        "is_noise_feature": [c.startswith("Noise_Feature_") for c in X.columns],
    }).sort_values(["selection_frequency", "mean_abs_coefficient"], ascending=False)
    return out


def plot_regression_outputs(results, best_estimator, X_test, y_test, feature_names):
    results_sorted = results.sort_values("test_rmse")

    plt.figure(figsize=(10, 5))
    x = np.arange(len(results_sorted))
    width = 0.36
    plt.bar(x - width/2, results_sorted["train_rmse"], width, label="Train RMSE")
    plt.bar(x + width/2, results_sorted["test_rmse"], width, label="Test RMSE")
    plt.xticks(x, results_sorted["model"], rotation=25, ha="right")
    plt.ylabel("RMSE")
    plt.title("Regularization study: train vs test error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "model_comparison_rmse.png", dpi=180)
    plt.close()

    pred = best_estimator.predict(X_test)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.8)
    mn = min(y_test.min(), pred.min())
    mx = max(y_test.max(), pred.max())
    plt.plot([mn, mx], [mn, mx], "--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Best model: actual vs predicted")
    plt.tight_layout()
    plt.savefig(FIGURES / "best_model_actual_vs_predicted.png", dpi=180)
    plt.close()

    residuals = y_test.to_numpy() - pred
    plt.figure(figsize=(7, 5))
    plt.scatter(pred, residuals, alpha=0.8)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted")
    plt.ylabel("Residual (actual - predicted)")
    plt.title("Residual diagnostics")
    plt.tight_layout()
    plt.savefig(FIGURES / "best_model_residuals.png", dpi=180)
    plt.close()

    if "scaler" in best_estimator.named_steps and hasattr(best_estimator.named_steps["model"], "coef_"):
        coef = best_estimator.named_steps["model"].coef_
        coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coef})
        coef_df["abs_coef"] = coef_df["coefficient"].abs()
        coef_df = coef_df.sort_values("abs_coef", ascending=False)
        coef_df.to_csv(OUTPUTS / "best_model_coefficients.csv", index=False)
        top = coef_df.head(18).sort_values("coefficient")
        plt.figure(figsize=(9, 7))
        plt.barh(top["feature"], top["coefficient"])
        plt.xlabel("Standardized coefficient")
        plt.title("Best linear model: strongest coefficients")
        plt.tight_layout()
        plt.savefig(FIGURES / "best_model_coefficients.png", dpi=180)
        plt.close()


def classification_extension(df):
    # The assignment mentions ROC/AUC, which is not a regression metric.
    # To use it correctly, we add a separate 3-class classification experiment.
    y_class = pd.qcut(df[TARGET], q=3, labels=["Low", "Medium", "High"])
    X = df.drop(columns=[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_class, test_size=0.25, random_state=RANDOM_STATE, stratify=y_class
    )
    pipe = make_scaled_pipeline(LogisticRegression(max_iter=5000))
    search = GridSearchCV(
        pipe,
        {"model__C": np.logspace(-3, 3, 25)},
        cv=5,
        scoring="roc_auc_ovr",
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    proba = search.predict_proba(X_test)
    classes = search.best_estimator_.named_steps["model"].classes_
    y_bin = label_binarize(y_test, classes=classes)
    auc = roc_auc_score(y_bin, proba, multi_class="ovr", average="macro")

    metrics = {
        "best_C": float(search.best_params_["model__C"]),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "macro_roc_auc_ovr": float(auc),
    }
    (OUTPUTS / "classification_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cls in enumerate(classes):
        RocCurveDisplay.from_predictions(y_bin[:, i], proba[:, i], name=str(cls), ax=ax)
    ax.plot([0, 1], [0, 1], "--")
    ax.set_title("ROC curves — 3-class energy efficiency extension")
    fig.tight_layout()
    fig.savefig(FIGURES / "classification_roc_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax)
    ax.set_title("Classification extension: confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES / "classification_confusion_matrix.png", dpi=180)
    plt.close(fig)
    return metrics


def train_deployment_model(df):
    # Deployment model uses only real interpretable inputs — synthetic Noise_* columns are excluded.
    deployment_features = [
        c for c in df.columns
        if c != TARGET and not c.startswith("Noise_Feature_")
    ]
    X = df[deployment_features]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    pipe = make_scaled_pipeline(Lasso(max_iter=30000))
    search = GridSearchCV(
        pipe,
        {"model__alpha": np.logspace(-3, 1, 30)},
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    deploy_metrics = {
        "alpha": float(search.best_params_["model__alpha"]),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "test_r2": float(r2_score(y_test, pred)),
        "features": deployment_features,
    }

    # Ablation: do synthetic noise columns actually help?
    all_features = [c for c in df.columns if c != TARGET]
    ablation_rows = [{
        "feature_set": "Interpretable features only",
        "n_features": len(deployment_features),
        "test_rmse": deploy_metrics["test_rmse"],
        "test_mae": deploy_metrics["test_mae"],
        "test_r2": deploy_metrics["test_r2"],
    }]
    Xa = df[all_features]
    Xa_train, Xa_test, ya_train, ya_test = train_test_split(
        Xa, y, test_size=0.2, random_state=RANDOM_STATE
    )
    all_pipe = make_scaled_pipeline(Lasso(max_iter=30000))
    all_search = GridSearchCV(
        all_pipe,
        {"model__alpha": np.logspace(-3, 1, 30)},
        cv=5, scoring="neg_mean_squared_error", n_jobs=1,
    )
    all_search.fit(Xa_train, ya_train)
    all_pred = all_search.predict(Xa_test)
    all_rmse = float(np.sqrt(mean_squared_error(ya_test, all_pred)))
    all_mae = float(mean_absolute_error(ya_test, all_pred))
    all_r2 = float(r2_score(ya_test, all_pred))
    ablation_rows.append({
        "feature_set": "All features incl. 10 synthetic noise",
        "n_features": len(all_features),
        "test_rmse": all_rmse,
        "test_mae": all_mae,
        "test_r2": all_r2,
    })
    ablation = pd.DataFrame(ablation_rows)
    ablation.to_csv(OUTPUTS / "feature_ablation_results.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(ablation["feature_set"], ablation["test_rmse"])
    plt.ylabel("Holdout RMSE")
    plt.title("Ablation study: synthetic noise features")
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_ablation_rmse.png", dpi=180)
    plt.close()

    # Learning curve: quantify whether more data would likely help.
    train_sizes, train_scores, val_scores = learning_curve(
        clone(search.best_estimator_), X, y,
        cv=4, scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.25, 1.0, 6), n_jobs=1,
    )
    train_rmse = -train_scores.mean(axis=1)
    val_rmse = -val_scores.mean(axis=1)
    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_rmse, "o-", label="Train RMSE")
    plt.plot(train_sizes, val_rmse, "o-", label="Validation RMSE")
    plt.xlabel("Training examples")
    plt.ylabel("RMSE")
    plt.title("Learning curve — deployment Lasso model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "learning_curve.png", dpi=180)
    plt.close()

    final_model = clone(search.best_estimator_).fit(X, y)
    joblib.dump(final_model, MODELS / "energy_efficiency_lasso.joblib")
    deploy_metrics["ablation"] = ablation_rows
    (MODELS / "deployment_metadata.json").write_text(json.dumps(deploy_metrics, indent=2), encoding="utf-8")
    return deploy_metrics


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    data_audit = {
        "rows": int(df.shape[0]),
        "columns_including_target": int(df.shape[1]),
        "features": int(X.shape[1]),
        "noise_features": int(sum(c.startswith("Noise_Feature_") for c in X.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "target_mean": float(y.mean()),
    }
    (OUTPUTS / "data_audit.json").write_text(json.dumps(data_audit, indent=2), encoding="utf-8")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    fitted, tuning = fit_regression_models(X_train, y_train)
    (OUTPUTS / "best_hyperparameters.json").write_text(json.dumps(tuning, indent=2, default=float), encoding="utf-8")

    rows = [metrics_row(name, est, X_train, X_test, y_train, y_test) for name, est in fitted.items()]
    results = pd.DataFrame(rows).sort_values("test_rmse")
    results.to_csv(OUTPUTS / "holdout_results.csv", index=False)

    cv_results = repeated_cv_summary(fitted, X, y)
    cv_results.to_csv(OUTPUTS / "repeated_cv_results.csv", index=False)

    best_name = results.iloc[0]["model"]
    best_estimator = fitted[best_name]
    plot_regression_outputs(results, best_estimator, X_test, y_test, X.columns)

    # Feature-selection stability is computed with the tuned Lasso alpha.
    lasso = fitted["Lasso (L1)"]
    lasso_alpha = float(lasso.named_steps["model"].alpha)
    stability = lasso_feature_stability(X, y, lasso_alpha, n_boot=120)
    stability.to_csv(OUTPUTS / "lasso_feature_stability.csv", index=False)

    top = stability.head(18).sort_values("selection_frequency")
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["selection_frequency"])
    plt.xlabel("Selection frequency across 120 bootstrap samples")
    plt.xlim(0, 1.02)
    plt.title("Lasso feature-selection stability")
    plt.tight_layout()
    plt.savefig(FIGURES / "lasso_feature_stability.png", dpi=180)
    plt.close()

    classification_metrics = classification_extension(df)
    deploy_metrics = train_deployment_model(df)

    summary = {
        "best_holdout_model": best_name,
        "best_holdout_test_rmse": float(results.iloc[0]["test_rmse"]),
        "best_holdout_test_r2": float(results.iloc[0]["test_r2"]),
        "lasso_alpha_for_stability": lasso_alpha,
        "classification_extension": classification_metrics,
        "deployment_model": deploy_metrics,
        "important_note": "ROC/AUC is used only in the separate classification extension; it is not a regression metric.",
    }
    (OUTPUTS / "project_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
