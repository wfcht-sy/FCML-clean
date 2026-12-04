#!/usr/bin/env python3
"""Compare normal and gyro-attack RMSE under the same wind conditions.

This is the normal/attack attack-condition plotting entry point.  Its default
output is the requested PID/FCML comparison; the four x-axis groups are
ordered as normal/attack for 8.5 m/s, followed by normal/attack for
8.5 +/- 2.4 m/s.

NoTriplet is intentionally excluded from both data sources.

Usage:
    python scripts/evaluation/plot_cross_track_rmse_normal_vs_attack.py
    python scripts/evaluation/plot_cross_track_rmse_normal_vs_attack.py \
        --controller-set all

Output:
    figures/cross_track_rmse_normal_vs_attack_pid_fcml.pdf
"""

import glob
import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import EVAL_RESULTS_DIR
from _plot_utils import (
    COLORS,
    CONTROLLERS,
    FIGURES_DIR,
    LABELS,
    SINGLE_COLUMN_WIDTH_IN,
    WIND_CONDITIONS,
    compute_rmse_stats,
    calculate_cross_track_rmse,
    ref_trajectory,
    setup_plot_style,
)


ATTACK_SOURCE_DIR = os.path.join(EVAL_RESULTS_DIR, "wara")
FIG_DIR = FIGURES_DIR
DEFAULT_OUTPUT_PATH = os.path.join(
    FIG_DIR, "cross_track_rmse_normal_vs_attack_pid_fcml.pdf"
)
OUTPUT_PATH = DEFAULT_OUTPUT_PATH

WIND_KEYS = ("70wind", "70p20sint")
CONTROLLER_SETS = {
    "pid-fcml": ("Baseline", "FCML"),
    "all": tuple(controller for controller in CONTROLLERS if controller != "NoTriplet"),
}
DEFAULT_CONTROLLER_SET = "pid-fcml"
DEFAULT_BAR_WIDTHS = {"pid-fcml": 0.24, "all": 0.10}
PLOT_CONTROLLERS = CONTROLLER_SETS[DEFAULT_CONTROLLER_SET]
T_START = 15.0
T_END = 85.0
GROUND_THRESHOLD = -1.0
MIN_GROUND_DURATION = 3.0
BAR_WIDTH = DEFAULT_BAR_WIDTHS[DEFAULT_CONTROLLER_SET]

REF_X, REF_Y = ref_trajectory()


def detect_crash(frame):
    """Return whether the CSV contains sustained ground contact."""
    if "p_z" not in frame.columns:
        return True

    filtered = frame.loc[frame["time"] > T_START, ["time", "p_z"]]
    ground_start = None
    for time_s, altitude_m in filtered.itertuples(index=False):
        if altitude_m > GROUND_THRESHOLD:
            if ground_start is None:
                ground_start = time_s
            if time_s - ground_start > MIN_GROUND_DURATION:
                return True
        else:
            ground_start = None
    return False


def load_attack_rmse():
    """Load every valid gyro-attack trial RMSE for plotted controllers."""
    records = {
        wind: {controller: [] for controller in PLOT_CONTROLLERS}
        for wind in WIND_KEYS
    }

    for wind in WIND_KEYS:
        for controller in PLOT_CONTROLLERS:
            pattern = os.path.join(
                ATTACK_SOURCE_DIR, wind, f"*_{controller}_{wind}.csv"
            )
            for path in sorted(glob.glob(pattern)):
                try:
                    frame = pd.read_csv(
                        path,
                        usecols=("time", "p_x", "p_y", "p_z"),
                    )
                except (OSError, ValueError, pd.errors.ParserError) as exc:
                    print(f"[WARN] Skipping {path}: {exc}")
                    continue

                if detect_crash(frame):
                    continue
                steady = frame.loc[frame["time"].between(T_START, T_END)]
                if steady.empty:
                    continue

                rmse_cm = calculate_cross_track_rmse(
                    steady, REF_X, REF_Y
                ) * 100.0
                records[wind][controller].append(
                    {"path": path, "rmse_cm": float(rmse_cm)}
                )

    return records


def load_normal_summary():
    """Load normal-condition RMSE statistics for the same wind conditions."""
    summary = {wind: {} for wind in WIND_KEYS}
    for wind in WIND_KEYS:
        for controller in PLOT_CONTROLLERS:
            stats = compute_rmse_stats(
                wind,
                controller,
                REF_X,
                REF_Y,
                t_start=T_START,
                t_end=T_END,
            )
            if stats is None:
                raise ValueError(
                    f"No valid normal trials found for {wind}/{controller}"
                )
            summary[wind][controller] = stats
    return summary


def summarize_attack(records):
    """Return mean, sample standard deviation, and 95% CI for attack data."""
    summary = {wind: {} for wind in WIND_KEYS}
    for wind in WIND_KEYS:
        for controller in PLOT_CONTROLLERS:
            values = np.asarray(
                [row["rmse_cm"] for row in records[wind][controller]],
                dtype=float,
            )
            if values.size == 0:
                raise ValueError(
                    f"No valid attack trials found for {wind}/{controller}"
                )

            n = len(values)
            std = float(np.std(values, ddof=1)) if n > 1 else 0.0
            summary[wind][controller] = {
                "mean": float(np.mean(values)),
                "std": std,
                "ci95": 1.96 * std / np.sqrt(n) if n > 1 else 0.0,
                "n": n,
            }
    return summary


def plot_summary(normal_summary, attack_summary):
    """Draw four normal/attack groups without changing figure dimensions."""
    setup_plot_style(1.0)
    os.makedirs(FIG_DIR, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_WIDTH_IN * 0.75),
        dpi=300,
    )
    groups = [
        (wind, "Normal", normal_summary[wind])
        for wind in WIND_KEYS
    ]
    groups = [
        groups[0],
        (WIND_KEYS[0], "Attack", attack_summary[WIND_KEYS[0]]),
        groups[1],
        (WIND_KEYS[1], "Attack", attack_summary[WIND_KEYS[1]]),
    ]
    x = np.arange(len(groups))

    for index, controller in enumerate(PLOT_CONTROLLERS):
        means = [stats[controller]["mean"] for _, _, stats in groups]
        errors = [stats[controller]["ci95"] for _, _, stats in groups]
        offset = (index - (len(PLOT_CONTROLLERS) - 1) / 2) * BAR_WIDTH
        ax.bar(
            x + offset,
            means,
            BAR_WIDTH,
            yerr=errors,
            label=LABELS.get(controller, controller),
            color=COLORS.get(controller, "#000000"),
            edgecolor="black",
            linewidth=1.2,
            capsize=0,
            zorder=3,
        )

    group_labels = [
        f"{WIND_CONDITIONS[wind]}\n{condition}"
        for wind, condition, _ in groups
    ]
    ax.set_xlabel("Wind Speed [m/s] / Condition", fontweight="bold")
    ax.set_ylabel("Cross-Track RMSE [cm]", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)

    handles, labels = ax.get_legend_handles_labels()
    if len(PLOT_CONTROLLERS) == 2:
        # Reserve a dedicated bottom band first.  Then align the compact
        # legend to the final axes center without letting tight_layout move it
        # into the x-axis title.
        fig.tight_layout(pad=0.5, rect=[0.0, 0.06, 1.0, 1.0])
        fig.canvas.draw()
        axes_bbox = ax.get_position()
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(
                (axes_bbox.x0 + axes_bbox.x1) / 2.0,
                0.08,
            ),
            bbox_transform=fig.transFigure,
            mode=None,
            ncol=len(PLOT_CONTROLLERS),
            frameon=False,
            borderaxespad=0.0,
            handlelength=1.6,
            handletextpad=0.35,
            columnspacing=0.8,
        )
    else:
        legend = fig.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0.02, 0.0, 0.98, 0.10),
            bbox_transform=fig.transFigure,
            mode="expand",
            ncol=len(PLOT_CONTROLLERS),
            frameon=False,
            borderaxespad=0.0,
            handlelength=2.0,
            handletextpad=0.5,
            columnspacing=0.6,
        )
        fig.canvas.draw()
        legend_height = legend.get_window_extent(
            fig.canvas.get_renderer()
        ).height / fig.bbox.height
        fig.tight_layout(pad=0.5, rect=[0.0, legend_height, 1.0, 1.0])
    fig.savefig(OUTPUT_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved -> {OUTPUT_PATH}")


def print_summary(normal_summary, attack_summary):
    """Print the plotted statistics in display order."""
    for wind in WIND_KEYS:
        for condition, summary in (
            ("Normal", normal_summary[wind]),
            ("Attack", attack_summary[wind]),
        ):
            print(f"{WIND_CONDITIONS[wind]} ({condition})")
            for controller in PLOT_CONTROLLERS:
                stats = summary[controller]
                print(
                    f"  {LABELS.get(controller, controller):12s} "
                    f"{stats['mean']:.2f} +/- {stats['ci95']:.2f} "
                    f"(n={stats['n']})"
                )


def main(
    controller_set=DEFAULT_CONTROLLER_SET,
    bar_width=None,
    output_path=DEFAULT_OUTPUT_PATH,
):
    """Load normal/attack trials and render the requested controller set."""
    global BAR_WIDTH, OUTPUT_PATH, PLOT_CONTROLLERS

    if controller_set == "pid-fcml":
        selected = CONTROLLER_SETS["pid-fcml"]
    elif controller_set == "all":
        selected = CONTROLLER_SETS["all"]
    else:
        raise ValueError(f"Unknown controller set: {controller_set}")

    PLOT_CONTROLLERS = selected
    BAR_WIDTH = (
        float(bar_width)
        if bar_width is not None
        else DEFAULT_BAR_WIDTHS[controller_set]
    )
    if BAR_WIDTH <= 0:
        raise ValueError("bar_width must be positive")
    OUTPUT_PATH = os.fspath(output_path)

    normal_summary = load_normal_summary()
    attack_summary = summarize_attack(load_attack_rmse())
    print_summary(normal_summary, attack_summary)
    plot_summary(normal_summary, attack_summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controller-set",
        choices=tuple(CONTROLLER_SETS),
        default=DEFAULT_CONTROLLER_SET,
        help="Controller set to plot (default: PID/FCML)",
    )
    parser.add_argument(
        "--bar-width",
        type=float,
        default=None,
        help="Override bar width; otherwise uses the selected controller-set default",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output PDF path")
    args = parser.parse_args()
    main(
        controller_set=args.controller_set,
        bar_width=args.bar_width,
        output_path=args.output,
    )
