"""Single batch entry point for feature generation and model comparison."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from .data import (attach_target, build_features, build_features_spark,
                   extract_archive, validate_feature_table)
from .eda import make_eda_plots


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Raw ZIP archive")
    source.add_argument("--data-dir", type=Path, help="Extracted raw data directory")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    parser.add_argument("--mlflow-uri", default=None, help="Defaults to MLflow's local ./mlruns store")
    parser.add_argument("--engine", choices=["pandas", "spark"], default=os.getenv("FEATURE_ENGINE", "pandas"), help="Feature build engine")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("telekom_churn")
    from .modeling import train_compare
    if args.mlflow_uri:
        import mlflow
        mlflow.set_tracking_uri(args.mlflow_uri)
    data_root = args.data_dir.resolve() if args.data_dir else extract_archive(args.archive.resolve(), args.output_dir / "extracted")
    log.info("Building subscriber features from %s", data_root)
    features, stats = (build_features_spark if args.engine == "spark" else build_features)(data_root)
    validate_feature_table(features)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.output_dir / "features.parquet", index=False)
    model_data = attach_target(features, data_root)
    validate_feature_table(model_data, require_target=True)
    model_data.to_parquet(args.output_dir / "model_data.parquet", index=False)
    stats.update({"labeled_subscribers": int(len(model_data)), "churn_rate": float(model_data.churned.mean()), "target_name": "churned", "target_horizon_days": None, "target_horizon_status": "unknown: source label has no churn/event date"})
    stats["feature_missing_rate"] = features.drop(columns=["subscriber_key"]).isna().mean().round(6).to_dict()
    stats["label_counts"] = {str(k): int(v) for k, v in model_data.churned.value_counts().sort_index().items()}
    eda_figures = make_eda_plots(model_data, args.output_dir / "figures")
    stats["eda_figures"] = [str(path.relative_to(args.output_dir)) for path in eda_figures]
    (args.output_dir / "eda_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info("Prepared %s labeled subscribers; churn rate %.3f", len(model_data), stats["churn_rate"])
    result = train_compare(model_data, args.output_dir, args.seeds)
    _write_report(args.output_dir, stats, result["comparison"], args.seeds)
    log.info("Batch complete; artifacts saved to %s", args.output_dir.resolve())


def _write_report(output_dir: Path, stats: dict, comparison: pd.DataFrame, seeds: list[int]) -> None:
    figure_list = "\n".join(f"- `figures/{name}`" for name in stats.get("eda_figures", []))
    lines = ["# Rostelecom churn baseline report", "", "## Data summary", "", f"- CDR records: {stats['cdr_rows']:,}", f"- Support tickets: {stats['ticket_rows']:,}", f"- Telemetry records: {stats['telemetry_rows']:,}", f"- Labeled subscribers: {stats['labeled_subscribers']:,}", f"- Positive label rate: {stats['churn_rate']:.2%}", f"- Feature count (including subscriber key): {stats['feature_count']}", "", "## Model comparison", "", comparison.to_markdown(index=False, floatfmt=".4f"), "", f"Repeated stratified holdout seeds: {', '.join(map(str, seeds))}.", "", "## EDA figures", "", figure_list, "- `figures/roc_pr_curves.png`", "", "## Target and validation caveat", "", "The source provides only a binary churn truth label without event dates or a defined observation cutoff. Scores here are for that proxy label and do not establish next-30-day performance. The source template also aggregates all available history, so a temporal holdout and leakage review are required before production scoring.", ""]
    (output_dir / "run_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
