# Pole Inspection Pipeline

This repo processes raw pole inspection files into cleaned datasets, engineered features, a model-ready table, and optional modeling artifacts.

NOTES: 

(1) I didn't upload the full raw data. IF you want to run the pipeline, make a directory in data called raw (data/raw) and put "Pole Project Seattle U" in it. 

(2) Going forward, if you want to make changes, please create a branch and then make a pull request to merge that branch into main.

## Main Flow

The canonical local pipeline is:

`extraction -> clean_standardize -> value_transform -> comment_features -> shell_thickness -> feature_engineering -> feature_schema`

By default, that produces:

- `data/processed/1_extracted_normalized.csv`
- `data/processed/2_clean_standardized.csv`
- `data/processed/3_value_transformed.csv`
- `data/processed/4_comment_features.csv`
- `data/processed/5_shell_thickness.csv`
- `data/processed/6_feature_engineered.csv`
- `data/processed/7_modeling.csv`

## Repo Layout

```text
src/pole_inspection/
  pipeline/    Core data-cleaning pipeline stages
  modeling/    Feature engineering, model-ready table prep, training
  config/      JSON config and mapping CSVs used by the pipeline
  reference/   Domain reference tables and lookup logic
  utils/       Shared helpers

scripts/
  run_full_pipeline.py                Run the full CSV pipeline end to end
  run_annual_refresh.py               Run the yearly pipeline+tuning/training workflow
  tune_model.py                       Run recall-first hyperparameter search
  promote_best_model.py               Promote a saved search winner into model_training.json
  seed_mappings_from_current_rules.py Refresh mapping CSVs from current rules
  visualize_model_run.py              Build plots from a saved modeling run

data/
  raw/         Source Excel/CSV/PDF inputs
  processed/   Canonical stage outputs used by the current codebase

artifacts/
  pipeline_runs/   Timestamped pipeline runs, staged outputs, and audit files
  modeling_runs/   Saved model runs, metrics, predictions, SHAP, and plots
  model_searches/  Hyperparameter search leaderboards and best-model summaries
  run_manifest.json
  validation_report.json
                 Latest promoted pipeline metadata

logs/
  extract_pipeline.log
                 Active extraction log

notebooks/
  Exploratory and analysis notebooks

tests/
  Unit and regression tests for the pipeline and modeling code
```

## What To Run

Run the full pipeline:

```powershell
python scripts/run_full_pipeline.py
```

Run tests:

```powershell
python -m unittest
```

Train the model from the model-ready dataset:

```powershell
python -m src.pole_inspection.modeling.train
```

That command now also writes visualization plots for the same run under
`artifacts/modeling_runs/<timestamp>/plots/`.
It also writes SHAP CSVs for rejected-pole risk drivers and protective
factors under `artifacts/modeling_runs/<timestamp>/`.

Run a recall-first hyperparameter search:

```powershell
python scripts/tune_model.py --iterations 24 --min-precision 0.6
```

That writes a search leaderboard under `artifacts/model_searches/<timestamp>/`
and then trains the best model into `artifacts/modeling_runs/<timestamp>/`.

Promote a tuned winner into the shared model defaults:

```powershell
python scripts/promote_best_model.py --search-dir artifacts/model_searches/<timestamp>
```

Run the yearly operator workflow in one command:

```powershell
python scripts/run_annual_refresh.py --mode tune --validation-year 2025 --test-year 2026
```

That runs the full pipeline, performs tuning, promotes the winning params into
`src/pole_inspection/config/model_training.json`, and then trains the final
model artifacts from the promoted defaults.

## Notes

- `data/processed/` holds the current canonical stage outputs.
- `artifacts/pipeline_runs/<timestamp>/` keeps the full history for each pipeline run.
- `artifacts/modeling_runs/<timestamp>/` keeps the full history for each model training run.
- If you are looking for the latest pipeline metadata, start with `artifacts/run_manifest.json` and `artifacts/validation_report.json`.
