"""Daily batch entry point; configure source data mount and Airflow image."""
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="rostelecom_churn_batch",
    description="Build churn features and compare baseline models",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["telecom", "ml"],
) as dag:
    run_pipeline = BashOperator(
        task_id="build_features_and_train",
        bash_command="python -m src.telekom_churn.run --archive ${RAW_ARCHIVE:-data/raw.zip} --output-dir artifacts",
    )
