"""Static exploratory plots for the churn feature table."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
TARGET = "churned"
ID = "subscriber_key"


def make_eda_plots(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Create a compact EDA figure set and return the generated file paths."""
    if frame.empty:
        raise ValueError("Cannot plot EDA for an empty dataset")
    if TARGET not in frame:
        raise ValueError(f"EDA data must include the {TARGET!r} target")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    created = []

    def save(fig: plt.Figure, name: str) -> None:
        path = output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        created.append(path)

    # Label prevalence is the first baseline needed to interpret model metrics.
    counts = frame[TARGET].astype(int).value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(["Retained (0)", "Churned (1)"], counts.values,
                  color=["#4C78A8", "#E45756"], width=0.62)
    ax.set(title="Target class balance", ylabel="Subscribers")
    ax.set_ylim(0, max(int(counts.max()) * 1.16, 1))
    ax.bar_label(bars, labels=[f"{v:,}\n{v / max(counts.sum(), 1):.1%}" for v in counts], padding=4)
    save(fig, "churn_class_balance.png")

    # Show the most incomplete input columns, including fully complete datasets.
    feature_cols = [c for c in frame.columns if c not in (ID, TARGET)]
    missing = frame[feature_cols].isna().mean()
    missing = missing[missing > 0].sort_values(ascending=False).head(20).sort_values()
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.32 * max(len(missing), 1))))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing feature values", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        ax.barh(missing.index.astype(str), missing.values * 100, color="#F2A541")
        ax.set(title="Feature missingness (top 20)", xlabel="Missing rows (%)")
        ax.set_xlim(left=0)
    save(fig, "feature_missingness.png")

    # Plot robustly clipped values to keep long-tailed telecom activity readable.
    preferred = [
        "days_since_last_call", "ticket_count", "total_bytes", "total_charge",
        "calls_change_ratio_30d", "avg_load", "avg_error_rate", "avg_latency",
    ]
    numeric = frame.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    selected = [c for c in preferred if c in numeric][:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    flat = axes.ravel()
    sample = frame if len(frame) <= 60_000 else frame.sample(60_000, random_state=17)
    for ax, col in zip(flat, selected):
        vals = pd.to_numeric(sample[col], errors="coerce")
        lower, upper = vals.quantile([0.01, 0.99]).tolist()
        vals = vals.clip(lower=lower, upper=upper)
        if lower >= 0 and upper > 50:
            vals = np.log1p(vals)
            xlabel = f"log1p({col})"
        else:
            xlabel = col
        for label, color, name in ((0, "#4C78A8", "Retained"), (1, "#E45756", "Churned")):
            mask = sample[TARGET].astype(int) == label
            data = vals[mask].dropna()
            if not data.empty:
                ax.hist(data, bins=35, density=True, histtype="step", linewidth=1.8,
                        color=color, label=name)
        ax.set(title=col.replace("_", " "), xlabel=xlabel, ylabel="Density")
        ax.legend(frameon=False)
    for ax in flat[len(selected):]:
        ax.set_visible(False)
    fig.suptitle("Numeric feature distributions by churn label", y=1.02, fontsize=14)
    save(fig, "numeric_distributions_by_churn.png")

    # Correlation of a limited, human-readable telecom feature subset.
    corr_candidates = [
        "total_duration", "total_bytes", "total_charge", "total_calls",
        "roaming_share", "unique_nodes", "active_days", "days_since_last_call",
        "calls_per_day", "ticket_count", "avg_load", "avg_error_rate",
    ]
    corr_cols = [c for c in corr_candidates if c in numeric and frame[c].nunique(dropna=True) > 1]
    if len(corr_cols) >= 2:
        corr = frame[corr_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(9, 7.5))
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=45, ha="right")
        ax.set_yticks(range(len(corr_cols)), corr_cols)
        ax.set_title("Correlation between selected numeric features")
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        save(fig, "numeric_feature_correlation.png")

    # Churn rates across the major categorical dimensions, with small groups removed.
    category_cols = [c for c in ("main_tariff", "main_service", "main_category", "main_channel") if c in frame]
    if category_cols:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for ax, col in zip(axes.ravel(), category_cols):
            grouped = frame.groupby(col, dropna=False)[TARGET].agg(["mean", "count"])
            grouped = grouped[grouped["count"] >= max(30, int(len(frame) * 0.001))]
            grouped = grouped.sort_values("count", ascending=False).head(10).sort_values("mean")
            if grouped.empty:
                ax.set_visible(False)
                continue
            labels = grouped.index.fillna("missing").astype(str)
            ax.barh(labels, grouped["mean"] * 100, color="#E45756")
            ax.set(title=col.replace("_", " "), xlabel="Churned subscribers (%)")
            ax.set_xlim(0, max(1.0, float(grouped["mean"].max() * 100) + 9))
            for y, (rate, count) in enumerate(zip(grouped["mean"], grouped["count"])):
                ax.text(rate * 100, y, f"  n={count:,}", va="center", fontsize=8)
        for ax in axes.ravel()[len(category_cols):]:
            ax.set_visible(False)
        fig.suptitle("Churn rate by category (groups with sufficient support)", y=1.02, fontsize=14)
        save(fig, "churn_rate_by_category.png")

    LOG.info("Created %d EDA figures in %s", len(created), output_dir)
    return created
