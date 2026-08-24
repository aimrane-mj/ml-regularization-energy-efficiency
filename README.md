# Regularization vs Overfitting — Energy Efficiency Study

**Aimrane Mejhoudi · Machine Learning · Master D3SI S1**

A documented, deployable study of how regularization affects generalization on a small energy-efficiency regression dataset containing deliberately irrelevant features. The training workflow is reproducible when the locally supplied academic CSV is available.

## Main question

> Which regularization strategy generalizes best when the dataset is small and contains irrelevant inputs?

## Models compared

- Linear Regression
- Ridge (L2)
- Lasso (L1)
- ElasticNet
- Decision Tree with structural regularization
- Random Forest as a contextual benchmark

The saved interactive predictor uses **Lasso** on interpretable, non-noise inputs only.

## Verified results

On the stored 80/20 holdout split:

| Model | Test RMSE | Test R² |
|---|---:|---:|
| ElasticNet | 5.79 | 0.876 |
| Lasso | 5.82 | 0.875 |
| Random Forest benchmark | 6.15 | 0.860 |
| Ridge | 6.49 | 0.844 |
| Linear Regression | 6.50 | 0.844 |
| Regularized Decision Tree | 7.76 | 0.777 |

Repeated cross-validation ranks **Lasso and ElasticNet almost identically**, with mean CV R² around 0.914.

The deployment Lasso excludes the ten synthetic noise features and achieves approximately **R² 0.875 / RMSE 5.82** on its holdout evaluation.

## Why the deployment model is Lasso instead of the holdout winner

ElasticNet has the lowest single holdout RMSE by a very small margin. Lasso is used for the demo because it is compact, interpretable, supports feature selection, and performs essentially the same on the stored evaluation.

## Methodological corrections

The assignment asks for AUC/ROC alongside regression metrics. ROC/AUC is not defined for a continuous regression target, so the main study uses **MAE, RMSE, MSE and R²**. A separate 3-class classification experiment is retained only to demonstrate ROC/AUC correctly.

## Source discrepancy

The local project dataset and original notebook contain **200 rows and 24 columns**, while the original written article says **768 samples with 8 features**. See [`DATA_NOTES.md`](DATA_NOTES.md). The raw CSV is intentionally excluded from the public repository; the discrepancy and reproducible results remain documented.

## Structure

```text
.
├── app.py
├── DATA_NOTES.md
├── data/
│   └── README.md
├── docs/
│   └── README.md
├── models/
│   ├── deployment_metadata.json
│   └── energy_efficiency_lasso.joblib
├── notebooks/
│   └── portfolio_analysis.ipynb
├── outputs/
│   ├── figures/
│   └── *.csv / *.json
├── src/
│   └── train_and_evaluate.py
└── tests/
    └── test_project.py
```

## Run the app

The public demo uses the saved model, metrics and figures; it does **not** require the raw CSV.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Re-run the analysis

Retraining is optional and is the only step that requires the source data. Place the locally supplied `efficacite_energetique_Dataset.csv` in the `data/` directory, then run:

```bash
python src/train_and_evaluate.py
```

## Run tests

```bash
pip install -r requirements-test.txt
python -m pytest -q
```


## Interface

The Streamlit interface uses an industrial black/yellow visual system. This affects presentation only; model training, saved metrics and deployment logic are unchanged.
