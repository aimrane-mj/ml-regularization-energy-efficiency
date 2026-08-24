# Dataset and source notes

## Actual submitted data

The locally supplied file `data/efficacite_energetique_Dataset.csv` contains:

- **200 rows**
- **24 columns total**
- **23 predictors** + `Energy_Efficiency_Rating`
- **10 columns named `Noise_Feature_1` ... `Noise_Feature_10`**
- one-hot orientation and glazing-type columns

The original submitted notebook also prints `Shape: (200, 24)`.

The raw CSV is intentionally excluded from the public repository. The saved model,
evaluation outputs and figures remain available for reviewing and running the portfolio app.

## Discrepancy in the accompanying article

The original article states that the Energy Efficiency dataset has **768 samples and 8 features**. That statement does not match the CSV or the original notebook included in this repository.

The repository does **not** silently reconcile the two sources. The local CSV and original
academic submission are treated as source material, while this public repository presents
the cleaned portfolio analysis and explicitly documents the discrepancy.

## Scope of the current reproducible analysis

The reproducible scikit-learn workflow focuses on:

- Linear Regression
- Ridge
- Lasso
- ElasticNet
- a regularized Decision Tree
- a Random Forest benchmark for context

The original notebook/article also contain neural-network experiments. Those files remain
in the private academic archive and are not part of the public deployment pipeline.

## ROC/AUC note

The assignment requests MSE, R² and AUC/ROC. AUC/ROC is not a regression metric for a continuous target. The current workflow therefore:

- uses MAE, RMSE, MSE and R² for regression;
- keeps a **separate 3-class classification extension** solely to demonstrate ROC/AUC correctly.
