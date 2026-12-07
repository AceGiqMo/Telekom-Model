# Rostelecom churn prediction

Batch baseline for ranking subscribers by churn risk from CDR, support tickets and network telemetry. The workflow creates a subscriber-level Parquet feature table, compares LightGBM and CatBoost, saves evaluation artifacts, and logs model runs to MLflow.

## Important target definition

The supplied feature builder template joins `reference/churn_truth.csv` on `subscriber_key` and provides only a binary `churned` label. It has no churn event date or observation cutoff. This project therefore evaluates the available binary label as a proxy; it **cannot claim a calibrated probability of churn specifically in the next 30 days**. Before operational deployment, provide dated churn outcomes and an as-of date, then build point-in-time snapshots with a 30-day label window and a forward-in-time holdout. The report includes this limitation so the output is not mistaken for a validated 30-day forecast.

## Data

Expected extracted layout (partition folders are discovered recursively):

```text
raw/
  cdr/dt=*/cdr.csv
  tickets/dt=*/tickets.csv
  telemetry/dt=*/telemetry.jsonl
  reference/churn_truth.csv
```

Use the configured DVC Google Drive remote to obtain the source data (`dvc pull raw.zip.dvc` when that pointer is available). Otherwise put the archive at `data/raw.zip` or pass its path to the command. Do not commit OAuth client credentials. Extracted data, model outputs, and MLflow runs are ignored by Git.

When a run creates a feature table that should be versioned in the configured Drive remote, track and upload it explicitly:

```bash
dvc add artifacts/features.parquet
git add artifacts/features.parquet.dvc artifacts/.gitignore
dvc push artifacts/features.parquet.dvc
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc pull                         # if the project has DVC-tracked data
python -m src.telekom_churn.run --archive data/raw.zip --output-dir artifacts
```

For an already extracted directory:

```bash
python -m src.telekom_churn.run --data-dir data/raw --output-dir artifacts --seeds 17 42 73
```

The entry point supports `--engine pandas|spark`; Spark mode aggregates the raw partitions in distributed DataFrames and collects the compact subscriber feature table for local model training. Local runs default to Pandas; the Docker image defaults to Spark to stay within container memory limits. Spark mode requires a working Java runtime and PySpark. CatBoost and LightGBM are both included in the environment specification.

## Outputs

`artifacts/` contains `features.parquet`, `model_data.parquet`, `model_comparison.csv` (mean and standard deviation across seeds), per-seed metrics, holdout predictions, feature importance, `eda_summary.json`, and `run_report.md`. EDA plots and `roc_pr_curves.png` are saved together under `artifacts/figures/`: class balance, feature missingness, numeric distributions by label, numeric correlations, churn rate by tariff/service/ticket category/channel, and ROC/precision-recall curves. MLflow records parameters, metrics, and model artifacts in the local `mlruns/` store by default (`MLFLOW_TRACKING_URI` can point to a managed server).

Features are built using all available historical source rows as in the supplied template. If this archive contains activity after the intended scoring date, the result has temporal leakage and must not be used for deployment. Supply a scoring cutoff and dated target before claiming forward-looking performance.

## Local quality checks

```bash
python -m unittest discover -s tests -v
```

## Operations

```bash
docker build -t rostelecom-churn .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" rostelecom-churn \
  --archive data/raw.zip --output-dir artifacts
```

An Airflow DAG is provided at `dags/churn_batch.py`. It invokes the same tested entry point and can be deployed in an Airflow image with the requirements installed. CI runs unit tests and import/compile checks. Production rollout still needs a point-in-time label, drift and calibration monitoring, access controls for subscriber identifiers, and a retention-offer experiment.

## Architecture

```mermaid
flowchart LR
  A[Google Drive via DVC] --> B[raw.zip / raw partitions]
  B --> C[Batch ingestion and schema validation]
  C --> D[CDR + ticket + telemetry features]
  D --> E[features.parquet]
  E --> F[Label join and input validation]
  F --> G[LightGBM and CatBoost, repeated seeds]
  G --> H[Metrics, predictions, report, plots]
  G --> I[MLflow tracking and model artifacts]
  H --> J[Retention team batch scoring]
```

## Feature notes

The feature builder cleans duplicate/malformed records, aggregates usage and support contacts, links the subscriber's most-used network node to telemetry, and adds activity recency, usage rates, categorical modes, and recent-versus-prior usage deltas when timestamps are present. Subscriber identifiers and direct label fields are excluded from model inputs. Missing telemetry and absent ticket history are represented explicitly.
