# Freight rate prediction

This solution trains a future-facing freight-rate model and a separate model for the fixed December chart, whose inputs omit market, quote and coordinate features. See `assessment_report.pdf` for the chronological split, checks, results and the chart.

## Reproduce

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python solution.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
python report.py
```

Inputs are supplied at the root as `train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, and `december-chart-inputs.csv`. The script also accepts the assessment's `data/train_test.csv`, `data/validation.csv`, `data/validation_predictions_template.csv`, and `data/december_chart_inputs.csv` layout. The scorer validates the generated predictions and produces `scorer_results/candidate_december.png`; `report.py` incorporates that chart into the PDF. `results.json` records holdout metrics. Training uses a fixed seed and four CPU threads.

The final model uses only the labeled development data; the holdout selects its number of iterations, then the model is refit on all labeled rows. The December chart model deliberately uses only fields supplied for that scenario. Both produce positive rates. The assessment's external validation metrics are not available locally.

The report includes exploratory counts and error-segment diagnostics calculated for the supplied assessment dataset; these narrative figures are fixed in `report.py`, while headline holdout metrics are read from `results.json`. If the input data or model changes, recompute and update the narrative before regenerating the report. The model assumes the supplied `market_index` and `quote_signal` are available at prediction time; their real-world timing and provenance should be verified before deployment.
