"""Raw telecom ingestion, feature engineering, and data contracts."""
from __future__ import annotations

import json
import logging
import os
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when input data cannot satisfy the pipeline contract."""


def extract_archive(archive: Path, destination: Path) -> Path:
    """Extract a raw archive safely and return its data root."""
    if not archive.is_file():
        raise FileNotFoundError(f"Raw archive not found: {archive}")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for item in zf.infolist():
            target = (root / item.filename).resolve()
            if target != root and root not in target.parents:
                raise DataValidationError(f"Unsafe path in archive: {item.filename}")
        zf.extractall(root)
    return locate_data_root(root)


def locate_data_root(path: Path) -> Path:
    """Find the directory containing the raw/ or reference/ tree."""
    path = path.resolve()
    candidates = [path, *path.iterdir()] if path.is_dir() else []
    for candidate in candidates:
        if (candidate / "raw").exists() or (candidate / "reference").exists():
            return candidate
    return path


def _read_many(paths: Iterable[Path], *, jsonl: bool = False) -> pd.DataFrame:
    chunks = []
    for path in sorted(paths):
        try:
            frame = pd.read_json(path, lines=True) if jsonl else pd.read_csv(path, low_memory=False)
            chunks.append(frame)
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError, OSError) as exc:
            LOG.warning("Skipping unreadable input %s (%s)", path.name, exc)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _files(root: Path, *patterns: str) -> list[Path]:
    return [p for pattern in patterns for p in root.glob(pattern)]


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise DataValidationError(f"{name} missing required columns: {sorted(missing)}")


def _mode(values: pd.Series, default: str = "unknown") -> str:
    values = values.dropna().astype(str)
    modes = values.mode()
    return str(modes.iloc[0]) if not modes.empty else default


def _numeric(frame: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce").fillna(default) if column in frame else pd.Series(default, index=frame.index)


def build_features(data_root: Path) -> tuple[pd.DataFrame, dict]:
    """Build one row per subscriber from the supplied CDR/ticket/telemetry layout."""
    root = data_root / "raw" if (data_root / "raw").is_dir() else data_root
    cdr = _read_many(_files(root, "cdr/dt=*/cdr.csv", "cdr/*.csv"))
    tickets = _read_many(_files(root, "tickets/dt=*/tickets.csv", "tickets/*.csv"))
    telemetry = _read_many(_files(root, "telemetry/dt=*/telemetry.jsonl", "telemetry/*.jsonl"), jsonl=True)
    if cdr.empty:
        raise DataValidationError("No readable CDR files found under raw/cdr")
    _require_columns(cdr, {"subscriber_key"}, "CDR")
    cdr = cdr.drop_duplicates().dropna(subset=["subscriber_key"]).copy()
    cdr["subscriber_key"] = cdr["subscriber_key"].astype(str)
    if "event_ts" in cdr:
        cdr["event_ts"] = pd.to_datetime(cdr["event_ts"], errors="coerce", utc=True)
    else:
        cdr["event_ts"] = pd.NaT
    for col in ("duration_sec", "bytes_down", "charge", "roaming_flag"):
        cdr[col] = _numeric(cdr, col)
    cdr["duration_sec"] = cdr.duration_sec.clip(lower=0)
    cdr["bytes_down"] = cdr.bytes_down.clip(lower=0)
    for col in ("node_id", "service_type", "tariff_id", "region_id"):
        if col not in cdr:
            cdr[col] = "unknown"
        cdr[col] = cdr[col].fillna("unknown").astype(str)

    agg = cdr.groupby("subscriber_key", sort=False).agg(
        total_duration=("duration_sec", "sum"), avg_duration=("duration_sec", "mean"),
        total_bytes=("bytes_down", "sum"), avg_bytes=("bytes_down", "mean"),
        total_charge=("charge", "sum"), avg_charge=("charge", "mean"),
        total_calls=("subscriber_key", "size"), roaming_share=("roaming_flag", "mean"),
        unique_nodes=("node_id", "nunique"), unique_regions=("region_id", "nunique"),
        main_service=("service_type", _mode), main_tariff=("tariff_id", _mode),
        main_node=("node_id", _mode), first_call=("event_ts", "min"), last_call=("event_ts", "max"),
    ).reset_index()
    agg["active_days"] = (agg.last_call - agg.first_call).dt.total_seconds().div(86400).clip(lower=0).fillna(0)
    agg["days_since_last_call"] = (cdr.event_ts.max() - agg.last_call).dt.total_seconds().div(86400).clip(lower=0).fillna(0)
    agg["calls_per_day"] = agg.total_calls / (agg.active_days + 1)
    agg["bytes_per_call"] = agg.total_bytes / agg.total_calls.clip(lower=1)
    agg["charge_per_call"] = agg.total_charge / agg.total_calls.clip(lower=1)
    agg["duration_per_call"] = agg.total_duration / agg.total_calls.clip(lower=1)
    agg["log_total_bytes"] = np.log1p(agg.total_bytes)
    agg["log_avg_bytes"] = np.log1p(agg.avg_bytes)
    agg["first_call_hour"] = agg.first_call.dt.hour.fillna(-1)
    agg["last_call_hour"] = agg.last_call.dt.hour.fillna(-1)
    agg["last_call_day"] = agg.last_call.dt.dayofweek.fillna(-1)
    agg["is_weekend_user"] = agg.last_call_day.isin([5, 6]).astype(int)
    # Compare each subscriber's latest 30 days to the preceding 30 days when timestamps exist.
    if cdr.event_ts.notna().any():
        cutoff = cdr.event_ts.max() - pd.Timedelta(days=30)
        prev_cutoff = cutoff - pd.Timedelta(days=30)
        recent = cdr[cdr.event_ts > cutoff].groupby("subscriber_key").agg(recent_calls=("subscriber_key", "size"), recent_bytes=("bytes_down", "sum"), recent_charge=("charge", "sum"))
        prior = cdr[(cdr.event_ts > prev_cutoff) & (cdr.event_ts <= cutoff)].groupby("subscriber_key").agg(prior_calls=("subscriber_key", "size"), prior_bytes=("bytes_down", "sum"), prior_charge=("charge", "sum"))
        agg = agg.merge(recent, on="subscriber_key", how="left").merge(prior, on="subscriber_key", how="left")
        for col in ("recent_calls", "recent_bytes", "recent_charge", "prior_calls", "prior_bytes", "prior_charge"):
            agg[col] = agg[col].fillna(0)
        for name, current, previous in (("calls", "recent_calls", "prior_calls"), ("bytes", "recent_bytes", "prior_bytes"), ("charge", "recent_charge", "prior_charge")):
            agg[f"{name}_change_ratio_30d"] = (agg[current] - agg[previous]) / (agg[previous] + 1)

    if not tickets.empty:
        _require_columns(tickets, {"subscriber_key"}, "tickets")
        tickets = tickets.dropna(subset=["subscriber_key"]).copy()
        tickets["subscriber_key"] = tickets.subscriber_key.astype(str)
        tickets["ticket_id"] = tickets["ticket_id"] if "ticket_id" in tickets else 1
        t_agg = tickets.groupby("subscriber_key").agg(
            ticket_count=("ticket_id", "count"),
            main_category=("category", _mode) if "category" in tickets else ("subscriber_key", "size"),
            main_channel=("channel", _mode) if "channel" in tickets else ("subscriber_key", "size"),
            retention_contact=("retention_contact", "max") if "retention_contact" in tickets else ("subscriber_key", "size"),
        ).reset_index()
        agg = agg.merge(t_agg, on="subscriber_key", how="left")
    else:
        LOG.warning("No readable ticket records; filling ticket features with defaults")
        agg["ticket_count"] = 0
        agg["main_category"] = "no_tickets"
        agg["main_channel"] = "no_tickets"
        agg["retention_contact"] = 0
    agg["ticket_count"] = agg.ticket_count.fillna(0)
    for col in ("main_category", "main_channel"):
        agg[col] = agg[col].fillna("no_tickets").astype(str)
    agg["retention_contact"] = agg.retention_contact.fillna(0).astype(float)

    if not telemetry.empty and {"node_id", "load_pct"}.issubset(telemetry.columns):
        telemetry["node_id"] = telemetry.node_id.fillna("unknown").astype(str)
        measures = [c for c in ("load_pct", "error_rate", "latency_ms", "temperature_c") if c in telemetry]
        for col in measures:
            telemetry[col] = pd.to_numeric(telemetry[col], errors="coerce")
        named = {"load_pct": [("avg_load", "mean"), ("max_load", "max")], "error_rate": [("avg_error_rate", "mean"), ("max_error_rate", "max")], "latency_ms": [("avg_latency", "mean")], "temperature_c": [("avg_temperature", "mean")]}
        spec = {out: (col, operation) for col, pairs in named.items() if col in measures for out, operation in pairs}
        tel_agg = telemetry.groupby("node_id").agg(**spec).reset_index()
        agg = agg.merge(tel_agg, left_on="main_node", right_on="node_id", how="left", suffixes=("", "_telemetry"))
        agg = agg.drop(columns=["node_id"], errors="ignore")
    else:
        LOG.warning("No usable telemetry; telemetry features are set to missing")
    agg = agg.drop(columns=["first_call", "last_call"], errors="ignore")
    agg = agg.replace([np.inf, -np.inf], np.nan)
    stats = {"cdr_rows": int(len(cdr)), "ticket_rows": int(len(tickets)), "telemetry_rows": int(len(telemetry)), "subscribers": int(len(agg)), "feature_count": int(agg.shape[1] - 1), "cdr_start": str(cdr.event_ts.min()) if "event_ts" in cdr else None, "cdr_end": str(cdr.event_ts.max()) if "event_ts" in cdr else None}
    return agg, stats


def build_features_spark(data_root: Path) -> tuple[pd.DataFrame, dict]:
    """Aggregate raw partitions in Spark and collect only the subscriber feature table."""
    try:
        from pyspark.sql import SparkSession, functions as F, Window
    except ImportError as exc:
        raise RuntimeError("Spark engine requires pyspark; install requirements.txt and Java") from exc
    root = data_root / "raw" if (data_root / "raw").is_dir() else data_root
    cdr_paths = [str(p) for p in _files(root, "cdr/dt=*/cdr.csv", "cdr/*.csv")]
    ticket_paths = [str(p) for p in _files(root, "tickets/dt=*/tickets.csv", "tickets/*.csv")]
    telemetry_paths = [str(p) for p in _files(root, "telemetry/dt=*/telemetry.jsonl", "telemetry/*.jsonl")]
    if not cdr_paths:
        raise DataValidationError("No CDR files found under raw/cdr")
    spark = (SparkSession.builder
             .appName("rostelecom-churn-feature-builder")
             .master(os.getenv("SPARK_MASTER", "local[2]"))
             .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "1g"))
             .config("spark.sql.ansi.enabled", "false")
             .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "32"))
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    def mode_table(frame, key, column, output, fallback="unknown"):
        if column not in frame.columns:
            return None
        counts = frame.where(F.col(column).isNotNull()).groupBy(key, column).count()
        window = Window.partitionBy(key).orderBy(F.desc("count"), F.asc(column))
        return counts.withColumn("rank", F.row_number().over(window)).where("rank = 1").select(key, F.col(column).cast("string").alias(output))

    try:
        cdr = spark.read.option("header", True).option("inferSchema", True).csv(cdr_paths).dropDuplicates().where(F.col("subscriber_key").isNotNull())
        _require_columns(pd.DataFrame(columns=cdr.columns), {"subscriber_key"}, "CDR")
        defaults = {"duration_sec": 0.0, "bytes_down": 0.0, "charge": 0.0, "roaming_flag": 0.0}
        for column, default in defaults.items():
            if column not in cdr.columns:
                cdr = cdr.withColumn(column, F.lit(default))
            cdr = cdr.withColumn(column, F.greatest(F.coalesce(F.col(column).cast("double"), F.lit(default)), F.lit(0.0)) if column in ("duration_sec", "bytes_down") else F.coalesce(F.col(column).cast("double"), F.lit(default)))
        for column in ("node_id", "service_type", "tariff_id", "region_id"):
            if column not in cdr.columns:
                cdr = cdr.withColumn(column, F.lit("unknown"))
            cdr = cdr.withColumn(column, F.coalesce(F.col(column).cast("string"), F.lit("unknown")))
        if "event_ts" not in cdr.columns:
            cdr = cdr.withColumn("event_ts", F.lit(None).cast("timestamp"))
        else:
            raw_event_ts = F.col("event_ts").cast("string")
            parsed_timestamps = [
                F.to_timestamp(raw_event_ts),
                F.to_timestamp(raw_event_ts, "dd.MM.yyyy HH:mm:ss"),
                F.to_timestamp(raw_event_ts, "dd.MM.yyyy HH:mm"),
                F.to_timestamp(raw_event_ts, "yyyy-MM-dd HH:mm:ss"),
                F.to_timestamp(raw_event_ts, "yyyy-MM-dd'T'HH:mm:ss.SSSXXX"),
                F.to_timestamp(raw_event_ts, "yyyy-MM-dd'T'HH:mm:ssXXX"),
                F.to_timestamp(raw_event_ts, "yyyy-MM-dd'T'HH:mm:ss"),
            ]
            cdr = cdr.withColumn("event_ts", F.coalesce(*parsed_timestamps))
        agg = cdr.groupBy("subscriber_key").agg(
            F.sum("duration_sec").alias("total_duration"), F.avg("duration_sec").alias("avg_duration"),
            F.sum("bytes_down").alias("total_bytes"), F.avg("bytes_down").alias("avg_bytes"),
            F.sum("charge").alias("total_charge"), F.avg("charge").alias("avg_charge"),
            F.count(F.lit(1)).alias("total_calls"), F.avg("roaming_flag").alias("roaming_share"),
            F.countDistinct("node_id").alias("unique_nodes"), F.countDistinct("region_id").alias("unique_regions"),
            F.min("event_ts").alias("first_call"), F.max("event_ts").alias("last_call"),
        )
        for source, target in (("service_type", "main_service"), ("tariff_id", "main_tariff"), ("node_id", "main_node")):
            table = mode_table(cdr, "subscriber_key", source, target)
            if table is not None:
                agg = agg.join(table, "subscriber_key", "left")
        agg = agg.withColumn("active_days", F.greatest(F.coalesce(F.datediff("last_call", "first_call"), F.lit(0)), F.lit(0)))
        max_ts = cdr.agg(F.max("event_ts").alias("max_ts"))
        agg = agg.crossJoin(max_ts).withColumn("days_since_last_call", F.greatest(F.coalesce(F.datediff("max_ts", "last_call"), F.lit(0)), F.lit(0))).drop("max_ts")
        agg = agg.withColumn("calls_per_day", F.col("total_calls") / (F.col("active_days") + 1)).withColumn("bytes_per_call", F.col("total_bytes") / F.greatest(F.col("total_calls"), F.lit(1))).withColumn("charge_per_call", F.col("total_charge") / F.greatest(F.col("total_calls"), F.lit(1))).withColumn("duration_per_call", F.col("total_duration") / F.greatest(F.col("total_calls"), F.lit(1))).withColumn("log_total_bytes", F.log1p("total_bytes")).withColumn("log_avg_bytes", F.log1p("avg_bytes")).withColumn("first_call_hour", F.coalesce(F.hour("first_call"), F.lit(-1))).withColumn("last_call_hour", F.coalesce(F.hour("last_call"), F.lit(-1))).withColumn("last_call_day", F.coalesce(F.dayofweek("last_call") - 2, F.lit(-1))).withColumn("is_weekend_user", F.col("last_call_day").isin(5, 6).cast("int"))
        # Recent/prior volume features use a shared maximum event timestamp as the batch cutoff.
        batch_end = max_ts.first()["max_ts"]
        recent_cutoff = F.date_sub(F.to_date(F.lit(batch_end)), 30)
        prior_cutoff = F.date_sub(recent_cutoff, 30)
        by_window = cdr.groupBy("subscriber_key").agg(
            F.sum(F.when(F.to_date("event_ts") > recent_cutoff, 1).otherwise(0)).alias("recent_calls"),
            F.sum(F.when((F.to_date("event_ts") > prior_cutoff) & (F.to_date("event_ts") <= recent_cutoff), 1).otherwise(0)).alias("prior_calls"),
            F.sum(F.when(F.to_date("event_ts") > recent_cutoff, F.col("bytes_down")).otherwise(0)).alias("recent_bytes"),
            F.sum(F.when((F.to_date("event_ts") > prior_cutoff) & (F.to_date("event_ts") <= recent_cutoff), F.col("bytes_down")).otherwise(0)).alias("prior_bytes"),
            F.sum(F.when(F.to_date("event_ts") > recent_cutoff, F.col("charge")).otherwise(0)).alias("recent_charge"),
            F.sum(F.when((F.to_date("event_ts") > prior_cutoff) & (F.to_date("event_ts") <= recent_cutoff), F.col("charge")).otherwise(0)).alias("prior_charge"),
        )
        agg = agg.join(by_window, "subscriber_key", "left")
        for metric in ("calls", "bytes", "charge"):
            agg = agg.withColumn(f"{metric}_change_ratio_30d", (F.col(f"recent_{metric}") - F.col(f"prior_{metric}")) / (F.col(f"prior_{metric}") + 1))

        if ticket_paths:
            tickets = spark.read.option("header", True).option("inferSchema", True).csv(ticket_paths).dropDuplicates().where(F.col("subscriber_key").isNotNull())
            if "ticket_id" not in tickets.columns:
                tickets = tickets.withColumn("ticket_id", F.lit(1))
            t_agg = tickets.groupBy("subscriber_key").agg(F.count("ticket_id").alias("ticket_count"), F.max(F.col("retention_contact").cast("double")).alias("retention_contact") if "retention_contact" in tickets.columns else F.lit(0.0).alias("retention_contact"))
            for source, target in (("category", "main_category"), ("channel", "main_channel")):
                table = mode_table(tickets, "subscriber_key", source, target)
                if table is not None:
                    t_agg = t_agg.join(table, "subscriber_key", "left")
            agg = agg.join(t_agg, "subscriber_key", "left")
        else:
            agg = agg.withColumn("ticket_count", F.lit(0)).withColumn("retention_contact", F.lit(0.0)).withColumn("main_category", F.lit("no_tickets")).withColumn("main_channel", F.lit("no_tickets"))
        agg = agg.withColumn("ticket_count", F.coalesce("ticket_count", F.lit(0))).withColumn("retention_contact", F.coalesce("retention_contact", F.lit(0.0))).withColumn("main_category", F.coalesce("main_category", F.lit("no_tickets"))).withColumn("main_channel", F.coalesce("main_channel", F.lit("no_tickets")))

        if telemetry_paths:
            telemetry = spark.read.json(telemetry_paths)
            if {"node_id", "load_pct"}.issubset(telemetry.columns):
                expressions = []
                for source, outputs in (("load_pct", (("avg_load", F.avg), ("max_load", F.max))), ("error_rate", (("avg_error_rate", F.avg), ("max_error_rate", F.max))), ("latency_ms", (("avg_latency", F.avg),)), ("temperature_c", (("avg_temperature", F.avg),))):
                    if source in telemetry.columns:
                        expressions.extend(fn(F.col(source).cast("double")).alias(name) for name, fn in outputs)
                tel_agg = telemetry.groupBy("node_id").agg(*expressions)
                agg = agg.join(tel_agg, agg.main_node == tel_agg.node_id, "left").drop(tel_agg.node_id)
        result = agg.drop("first_call", "last_call").toPandas()
        result["subscriber_key"] = result.subscriber_key.astype(str)
        rows = {"cdr_rows": int(cdr.count()), "ticket_rows": int(tickets.count()) if ticket_paths else 0, "telemetry_rows": int(telemetry.count()) if telemetry_paths else 0, "subscribers": int(len(result)), "feature_count": int(result.shape[1] - 1), "cdr_start": str(cdr.agg(F.min("event_ts")).first()[0]), "cdr_end": str(cdr.agg(F.max("event_ts")).first()[0])}
        return result, rows
    finally:
        spark.stop()


def attach_target(features: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    """Join reference labels without leaking identifiers into feature columns."""
    candidates = [data_root / "reference" / "churn_truth.csv", data_root / "raw" / "reference" / "churn_truth.csv"]
    target_path = next((p for p in candidates if p.is_file()), None)
    if target_path is None:
        raise FileNotFoundError("Expected reference/churn_truth.csv under data root")
    labels = pd.read_csv(target_path, low_memory=False)
    _require_columns(labels, {"subscriber_key", "churned"}, "churn truth")
    labels = labels[["subscriber_key", "churned"]].dropna(subset=["subscriber_key"]).copy()
    labels["subscriber_key"] = labels.subscriber_key.astype(str)
    labels["churned"] = pd.to_numeric(labels.churned, errors="coerce")
    if labels.churned.isna().any() or not labels.churned.isin([0, 1]).all():
        raise DataValidationError("churned must contain only binary 0/1 values")
    if labels.subscriber_key.duplicated().any():
        raise DataValidationError("churn truth has duplicate subscriber_key values")
    result = features.merge(labels, on="subscriber_key", how="inner", validate="one_to_one")
    if result.empty:
        raise DataValidationError("No subscribers overlap between features and churn truth")
    return result


def validate_feature_table(frame: pd.DataFrame, *, require_target: bool = False) -> None:
    if frame.empty:
        raise DataValidationError("Feature table is empty")
    if "subscriber_key" not in frame or frame.subscriber_key.isna().any():
        raise DataValidationError("subscriber_key is missing or null")
    if frame.subscriber_key.duplicated().any():
        raise DataValidationError("Feature table must contain one row per subscriber")
    if require_target:
        _require_columns(frame, {"churned"}, "model table")
        if not frame.churned.isin([0, 1]).all():
            raise DataValidationError("churned must be binary")
