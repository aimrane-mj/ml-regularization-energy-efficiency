# Local dataset

The raw `efficacite_energetique_Dataset.csv` file is intentionally excluded from the
public repository. To reproduce training locally, place the supplied CSV in this directory
and run:

```bash
python src/train_and_evaluate.py
```

The portfolio app uses the saved model in `models/` and does not require the raw CSV.
