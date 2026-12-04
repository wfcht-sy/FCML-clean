#!/usr/bin/env python3
"""Archive six-fold validation data and plot the mean mechanism comparison."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

CONDITIONS = (
    ("nowind", "0.0 m/s", "#1f77b4"),
    ("10wind", "1.3 m/s", "#17becf"),
    ("20wind", "2.5 m/s", "#2ca02c"),
    ("30wind", "3.7 m/s", "#bcbd22"),
    ("40wind", "4.9 m/s", "#ff7f0e"),
    ("50wind", "6.1 m/s", "#d62728"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _plot_utils import FIGURES_DIR, SINGLE_COLUMN_WIDTH_IN, setup_plot_style


def load_curve(path):
    frame = pd.read_csv(path).dropna(subset=["val_mse"])
    return frame.sort_values("epoch").drop_duplicates("epoch").set_index("epoch")["val_mse"]

setup_plot_style(1.0)


MODELS = (
    ("neural_fly", "Neural-Fly (DAIML)", "#1f77b4", "baseline"),
    ("no_triplet", "FCML (No Triplet)", "#ff7f0e", "no_triplet"),
    ("fcml", "FCML", "#2ca02c", "baseline"),
)
Y_TICK_LABEL_PAD_POINTS = 2.0
LEGEND_BOTTOM_FRACTION = 0.0
LEGEND_ANCHOR_HEIGHT_FRACTION = 0.13


def model_root(root, model, group, condition):
    return (
        root
        / model
        / f"kfold_20260903_{group}_full300"
        / "baseline_none"
        / f"fold_{condition}"
    )


def fingerprint(path):
    resolved = path.resolve()
    relative_path = resolved.relative_to(PROJECT_ROOT).as_posix()
    return {
        "path": relative_path,
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def plot_curves(args):
    summary_rows = []
    source_rows = []
    means = {}
    fold_values = {}
    epoch_values = []

    for model, label, color, group in MODELS:
        folds = []
        for condition, _, _ in CONDITIONS:
            path = (
                model_root(args.input_dir, model, group, condition)
                / "logs/version_0/metrics.csv"
            )
            raw_curve = load_curve(path)
            task_count = 1 if model == "neural_fly" else 2
            curve = raw_curve / task_count
            if not np.array_equal(curve.index.to_numpy(), np.arange(300)):
                raise ValueError(f"Expected all 300 validation epochs: {path}")
            folds.append(curve.rename(condition))
            source_rows.append(
                {
                    "model": model,
                    "held_out": condition,
                    **fingerprint(path),
                }
            )
            epoch_values.extend(
                {
                    "model": model,
                    "held_out": condition,
                    "epoch": int(epoch) + 1,
                    "raw_val_mse": float(raw_curve.loc[epoch]),
                    "pooled_prediction_mse": float(value),
                    "divisor": task_count,
                }
                for epoch, value in curve.items()
            )
            summary_rows.append(
                {
                    "model": model,
                    "held_out": condition,
                    "best_val_mse": float(curve.min()),
                    "best_epoch": int(curve.idxmin()) + 1,
                    "final_val_mse": float(curve.iloc[-1]),
                    "logged_task_count": task_count,
                    "raw_best_val_mse": float(raw_curve.min()),
                    "raw_final_val_mse": float(raw_curve.iloc[-1]),
                }
            )

        values = pd.concat(folds, axis=1)
        means[model] = values.mean(axis=1)
        fold_values[model] = values

    random = np.random.default_rng(20261028)
    bootstrap_weights = random.multinomial(6, np.full(6, 1 / 6), size=20000).T / 6
    intervals = {}
    interval_rows = []
    for model, values in fold_values.items():
        bootstrap_means = values.to_numpy() @ bootstrap_weights
        lower, upper = np.quantile(bootstrap_means, [0.025, 0.975], axis=1)
        intervals[model] = lower, upper
        interval_rows.extend(
            {
                "model": model,
                "epoch": int(epoch) + 1,
                "mean": float(means[model].loc[epoch]),
                "ci95_lower": float(low),
                "ci95_upper": float(high),
            }
            for epoch, low, high in zip(values.index, lower, upper)
        )

    args.archive_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(epoch_values).to_csv(
        args.archive_dir / "validation_loss_values.csv", index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        args.archive_dir / "validation_summary.csv", index=False
    )
    pd.DataFrame(interval_rows).to_csv(
        args.archive_dir / "validation_mean_ci95.csv", index=False
    )
    (args.archive_dir / "validation_sources.json").write_text(
        json.dumps(
            {
                "normalization": (
                    "FCML and FCML without Triplet logged val_mse / 2; "
                    "Neural-Fly unchanged"
                ),
                "uncertainty": (
                    "Pointwise percentile bootstrap 95% CI of the arithmetic "
                    "six-fold mean; 20000 whole-fold resamples, seed 20261028, "
                    "paired weights across models. Describes empirical fold "
                    "resampling, not independent training-seed uncertainty; "
                    "CV training sets overlap. Not a simultaneous confidence band."
                ),
                "definition": (
                    "MSE pooled over equal-size anchor/positive prediction halves. "
                    "Adaptation halves fit A* and are not included in logged errors. "
                    "Constant full validation batches make epoch aggregation linear."
                ),
                "comparison_limit": (
                    "Neural-Fly uses raw held-out samples; FCML and FCML without "
                    "Triplet use DTW pairs. This corrects loss reduction, not "
                    "validation sampling differences."
                ),
                "sources": source_rows,
            },
            indent=2,
        )
    )

    y_min = min(values.to_numpy().min() for values in fold_values.values()) * 0.8
    initial_max = max(curve.iloc[0] for curve in means.values())
    y_max = np.exp(np.log(y_min) + np.log(initial_max / y_min) / 0.50)
    figure, axis = plt.subplots(
        figsize=(SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_WIDTH_IN * 0.75),
        dpi=300,
    )
    for model, label, color, _ in MODELS:
        curve = means[model]
        lower, upper = intervals[model]
        axis.fill_between(
            curve.index + 1,
            lower,
            upper,
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        axis.plot(
            curve.index + 1,
            curve,
            color=color,
            label=label,
            linewidth=1.8,
        )
    axis.set(
        xlabel="Epoch",
        ylabel="Validation MSE",
        xlim=(0, 300),
        ylim=(y_min, y_max),
    )
    axis.set_yscale("log")
    axis.grid(True, which="both", linestyle=":", alpha=0.35)
    # Tune the gap between the y-axis spine and its tick-number labels here.
    axis.tick_params(axis="y", which="both", pad=Y_TICK_LABEL_PAD_POINTS)

    handles, labels = axis.get_legend_handles_labels()
    legend = figure.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(
            0.0,
            LEGEND_BOTTOM_FRACTION,
            1.0,
            LEGEND_ANCHOR_HEIGHT_FRACTION,
        ),
        bbox_transform=figure.transFigure,
        mode="expand",
        ncol=3,
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.5,
    )
    figure.canvas.draw()
    legend_height = (
        legend.get_window_extent(figure.canvas.get_renderer()).height
        / figure.bbox.height
    )
    figure.tight_layout(pad=0.5, rect=[0.0, legend_height, 1.0, 1.0])
    plot_box = axis.get_position()
    # Re-anchor after tight_layout so legend edges follow the plot spines.
    legend.set_bbox_to_anchor(
        (
            plot_box.x0,
            LEGEND_BOTTOM_FRACTION,
            plot_box.width,
            LEGEND_ANCHOR_HEIGHT_FRACTION,
        ),
        transform=figure.transFigure,
    )

    args.figure_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure_output, dpi=300)
    plt.close(figure)
    print(f"Saved validation mean chart: {args.figure_output}")
    print(f"Archived intermediate data: {args.archive_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=PROJECT_ROOT / "results/experiments/ablation",
    )
    parser.add_argument(
        "--archive_dir",
        type=Path,
        default=PROJECT_ROOT / "results/experiments/training_ablation",
    )
    parser.add_argument(
        "--figure_output",
        type=Path,
        default=Path(FIGURES_DIR) / "validation_mse_mechanism_comparison.pdf",
    )
    args = parser.parse_args()
    args.input_dir = project_path(args.input_dir)
    args.archive_dir = project_path(args.archive_dir)
    args.figure_output = project_path(args.figure_output)
    plot_curves(args)


if __name__ == "__main__":
    main()
