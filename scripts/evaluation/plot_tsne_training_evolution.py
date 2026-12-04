#!/usr/bin/env python3
"""Render archived t-SNE training panels from their coordinate caches."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib.pyplot as plt
import numpy as np

from _plot_utils import SINGLE_COLUMN_WIDTH_IN, setup_plot_style

setup_plot_style(1.0)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path("results/experiments/tsne_training/manifest.json")

# All file paths are relative to the project root.
PANEL_DATA_FILES = {
    "initial": Path("results/experiments/tsne_training/cache/initial.npz"),
    "neural_fly_best": Path("results/experiments/tsne_training/cache/neural_fly_best.npz"),
    "no_triplet_intermediate": Path("results/experiments/tsne_training/cache/no_triplet_intermediate.npz"),
    "fcml_intermediate": Path("results/experiments/tsne_training/cache/fcml_intermediate.npz"),
    "no_triplet_final": Path("results/experiments/tsne_training/cache/no_triplet_final.npz"),
    "fcml_final": Path("results/experiments/tsne_training/cache/fcml_final.npz"),
}
OUTPUT_PATH = Path("figures/tsne_training_evolution.pdf")
WIND_COLORS = {
    "0.0 m/s": "#1f77b4",
    "1.3 m/s": "#17becf",
    "2.5 m/s": "#2ca02c",
    "3.7 m/s": "#bcbd22",
    "4.9 m/s": "#ff7f0e",
    "6.1 m/s": "#d62728",
}
WIND_SPEEDS = tuple(WIND_COLORS)
SINGLE_COLUMN_HEIGHT_IN = 6.8
PANEL_TITLE_FONT_SIZE = 9.0
SCATTER_MARKER_AREA = 3.0
EPOCH_LABEL_FONT_SIZE = 7.5


def load_panels():
    manifest = json.loads((PROJECT_ROOT / MANIFEST_PATH).read_text())
    panels = manifest["panels"]
    panel_ids = tuple(panel["id"] for panel in panels)
    if panel_ids != tuple(PANEL_DATA_FILES):
        raise ValueError("Manifest panel order does not match the source map")

    loaded = []
    for panel in panels:
        path = PROJECT_ROOT / PANEL_DATA_FILES[panel["id"]]
        with np.load(path, allow_pickle=False) as saved:
            coordinates = np.asarray(saved["coordinates"])
            labels = np.asarray(saved["labels"])
        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(labels) != len(coordinates):
            raise ValueError(f"Invalid plot arrays in {path}")
        loaded.append(
            (panel["title"], panel["epoch_text"], coordinates, labels)
        )
    return panels, loaded


def render():
    _, panels = load_panels()
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_HEIGHT_IN),
        dpi=300,
    )
    for axis, (title, epoch_text, coordinates, labels) in zip(axes.flat, panels):
        for wind in WIND_SPEEDS:
            points = coordinates[labels == wind]
            axis.scatter(
                points[:, 0],
                points[:, 1],
                c=WIND_COLORS[wind],
                s=SCATTER_MARKER_AREA,
                alpha=0.7,
                edgecolors="none",
                linewidths=0,
                label=wind,
            )
        center = (coordinates.max(axis=0) + coordinates.min(axis=0)) / 2
        span = np.ptp(coordinates, axis=0).max() * 0.55
        axis.set(
            xticks=[],
            yticks=[],
            aspect="equal",
            xlim=(center[0] - span, center[0] + span),
            ylim=(center[1] - span, center[1] + span),
        )
        axis.set_title(
            title,
            # fontsize=PANEL_TITLE_FONT_SIZE,
            fontweight="bold",
            pad=1.0,
        )
        axis.text(
            0.98,
            0.02,
            epoch_text,
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=EPOCH_LABEL_FONT_SIZE,
            color="#222222",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.0,
            },
            zorder=5,
        )
        for spine in axis.spines.values():
            spine.set_linewidth(0.6)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=6,
        frameon=False,
        handlelength=0.6,
        handletextpad=0.2,
        columnspacing=0.65,
        markerscale=2.5,
    )
    figure.subplots_adjust(
        left=0.008,
        right=0.992,
        top=0.96,
        bottom=0.06,
        hspace=0.12,
        wspace=0.02,
    )

    output_path = PROJECT_ROOT / OUTPUT_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    render()
