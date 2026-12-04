#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Online Tracking Comparison: DTW-Triplet (FCML) vs MSE-only (NoTriplet).

Compares online flight tracking performance between FCML and NoTriplet
using evaluation CSV files from all five wind conditions.

Preparation
-----------
Ensure that both FCML and NoTriplet flight records are available under
results/evaluation/normal/.

Execution
---------
Generate missing NoTriplet flight records:
    bash scripts/run_notriplet_eval.sh

Generate the comparison figure:
    python3 scripts/evaluation/plot_online_tracking_triplet_vs_no_triplet.py

Input:
    results/evaluation/normal/<wind>/

Output:
    figures/online_tracking_triplet_vs_no_triplet.pdf

The script prints mean horizontal cross-track error and RMSE statistics
to the terminal.
"""

import os
import sys
import glob
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.transforms import Bbox
from _plot_utils import (
    COLORS, WIND_CONDITIONS_HIGH as STANDARD_WINDS, SINGLE_COLUMN_WIDTH_IN,
    calculate_cross_track_errors, compute_rmse_stats, ref_trajectory,
    setup_plot_style,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config import EVAL_RESULTS_DIR, FIGURES_DIR

warnings.filterwarnings("ignore", category=UserWarning)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Configuration ─────────────────────────────────────────────────────────────
CTRL_D   = "FCML"           # [D] DTW-Triplet
CTRL_B   = "NoTriplet"      # [B] MSE-only
MAX_RMSE_TRIALS = 20

WIND_CONDITIONS = list(STANDARD_WINDS.items())
LABELS = {
    CTRL_D: "FCML",
    CTRL_B: "No Triplet",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_log(controller: str, wind_tag: str, ref_x, ref_y):
    """Load normal flight logs and return a path with per-run metrics."""
    paths = sorted(glob.glob(os.path.join(
        EVAL_RESULTS_DIR, "normal", wind_tag, f"*_{controller}_{wind_tag}.csv")))
    records = []
    for path in paths:
        df = pd.read_csv(path)
        values = df[["time", "p_x", "p_y"]].to_numpy()
        if df.empty or not np.isfinite(values).all():
            raise ValueError(f"Empty or non-finite flight log: {path}")
        records.append({
            "controller": controller, "wind_condition": wind_tag,
            "source_csv": os.path.relpath(path, os.path.dirname(EVAL_RESULTS_DIR)),
            "samples": len(df), "time_start_s": df["time"].min(),
            "time_end_s": df["time"].max(),
            "has_15_85_s_data": bool(df["time"].between(15, 85).any()),
            "crashed": _detect_crash(df),
            **_flight_quality(df),
        })
    if not records:
        return None, [], None

    print(
        f"Computing Fig. 1 cross-track RMSE: {controller} / {wind_tag} "
        f"({len(records)} completed runs)",
        flush=True,
    )
    rmse_indices = [
        i for i, record in enumerate(records)
        if not record["crashed"] and record["has_15_85_s_data"]
    ][:MAX_RMSE_TRIALS]
    rmse_paths = [paths[i] for i in rmse_indices]
    stats = compute_rmse_stats(
        wind_tag,
        controller,
        ref_x,
        ref_y,
        source_paths=rmse_paths,
    )
    if stats is None or len(stats["values"]) != len(rmse_paths):
        raise ValueError(
            f"Fig. 1 RMSE helper did not return one value per source log: "
            f"{controller} / {wind_tag}"
        )
    included_indices = set(rmse_indices)
    for record_index, record in enumerate(records):
        record["included_in_rmse_stats"] = record_index in included_indices
        if record["crashed"]:
            record["rmse_exclusion_reason"] = "altitude_crash"
        elif not record["has_15_85_s_data"]:
            record["rmse_exclusion_reason"] = "no_data_in_15_85_s_window"
        elif record_index not in included_indices:
            record["rmse_exclusion_reason"] = f"over_{MAX_RMSE_TRIALS}_trial_limit"
        else:
            record["rmse_exclusion_reason"] = ""
    for record_index, rmse_cm in zip(rmse_indices, stats["values"]):
        records[record_index]["cross_track_rmse_15_85_s_cm"] = float(rmse_cm)

    eligible = [i for i in rmse_indices if records[i]["quality_ok"]]
    if not eligible:
        raise ValueError(f"No valid flights: {controller} / {wind_tag}")
    selected = max(eligible, key=lambda i: records[i]["cross_track_rmse_15_85_s_cm"])
    for i, record in enumerate(records):
        record["selected"] = i == selected
        record["selection_rule"] = (
            "maximum_15_85_s_cross_track_rmse_among_quality_passed_"
            f"noncrashed_first_{MAX_RMSE_TRIALS}"
        )
    print(f"  {controller} / {wind_tag}: {len(paths)} runs; selected {paths[selected]}")
    return paths[selected], records, stats


def _flight_quality(df):
    """Check timing, feedback freshness, and tracking-phase altitude."""
    cols = ["p_x", "p_y", "p_z", "v_x", "v_y", "v_z"]
    if not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError("Non-finite position or velocity")
    times = df["time"].to_numpy()
    dt = np.diff(times)
    same = np.all(np.diff(df[cols].to_numpy(), axis=0) == 0, axis=1)
    start = None
    frozen = 0.0
    for i, unchanged in enumerate(same):
        if unchanged:
            if start is None:
                start = times[i]
            frozen = max(frozen, times[i + 1] - start)
        else:
            start = None
    steady = df.loc[df["time"].between(15, 85)]
    max_z = steady["p_z"].max()
    max_gap = float(dt.max()) if len(dt) else np.inf
    # 0.2 s is about ten nominal control periods; normal repeats last ~0.04 s.
    ok = (len(steady) > 0 and np.all(dt > 0) and times[0] <= 15
          and times[-1] >= 85 and max_gap <= 0.2 and frozen <= 0.2
          and max_z <= -1.0)
    return {"max_gap_s": max_gap, "max_frozen_s": frozen,
            "tracking_max_p_z_m": max_z, "quality_ok": bool(ok)}


def _detect_crash(df):
    """Detect sustained ground contact after initial ascent, in NED coordinates."""
    if "p_z" not in df:
        raise ValueError("Missing p_z for crash detection")
    start = None
    for time, z in df.loc[df["time"] > 15, ["time", "p_z"]].itertuples(index=False, name=None):
        if not np.isfinite(z):
            raise ValueError("Non-finite p_z for crash detection")
        if z > -1.0:
            if start is None:
                start = time
            if time - start > 3.0:
                return True
        else:
            start = None
    return False


def _load_log(path: str, ref_x, ref_y) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["cross_track_error_m"] = calculate_cross_track_errors(df, ref_x, ref_y)
    df["cross_track_error_cm"] = df["cross_track_error_m"] * 100.0
    return df


# ── Main comparison ───────────────────────────────────────────────────────────

def compare_online():
    setup_plot_style()
    ref_x, ref_y = ref_trajectory()

    # ── Collect data ──────────────────────────────────────────────────────
    data = {}
    missing = []
    source_metrics = []
    rmse_stats = {}
    for ctrl in [CTRL_D, CTRL_B]:
        data[ctrl] = {}
        rmse_stats[ctrl] = {}
        for wind_tag, _ in WIND_CONDITIONS:
            path, records, stats = _find_log(ctrl, wind_tag, ref_x, ref_y)
            source_metrics.extend(records)
            rmse_stats[ctrl][wind_tag] = stats
            if path:
                data[ctrl][wind_tag] = _load_log(path, ref_x, ref_y)
            else:
                missing.append(f"{ctrl} / {wind_tag}")

    if missing:
        raise FileNotFoundError("Missing normal batch groups: " + ", ".join(missing))

    ymax = max(df.loc[df["time"].between(15, 85), "cross_track_error_cm"].max()
               for runs in data.values() for df in runs.values())
    ylim = (0, np.ceil(ymax * 1.04 * 10) / 10)
    for with_summary in (False,):
        single_column_height_in = 4.3152
        fig = plt.figure(
            figsize=(SINGLE_COLUMN_WIDTH_IN, single_column_height_in),
            dpi=300,
        )
        grid = fig.add_gridspec(
            len(WIND_CONDITIONS),
            3,
            width_ratios=(1.0, 1.0, 0.11),
            hspace=0.08,
            wspace=0.03,
        )
        axes = np.empty((len(WIND_CONDITIONS), 2), dtype=object)
        summary_ax = None
        for row, (wind_tag, wind_label) in enumerate(WIND_CONDITIONS):
            wind_ax = fig.add_subplot(grid[row, 2])
            wind_ax.set_axis_off()
            wind_ax.text(
                0.5,
                0.5,
                f"{wind_label} m/s",
                transform=wind_ax.transAxes,
                rotation=270,
                ha="center",
                va="center",
                fontweight="bold",
            )
            for method_col, ctrl in enumerate((CTRL_B, CTRL_D)):
                if row == 0 and method_col == 0:
                    ax = fig.add_subplot(grid[row, method_col])
                else:
                    ax = fig.add_subplot(
                        grid[row, method_col],
                        sharex=axes[0, 0],
                        sharey=axes[0, 0],
                    )
                axes[row, method_col] = ax
                df = data[ctrl][wind_tag]
                error = df["cross_track_error_cm"]
                mask = df["time"].between(15, 85)
                ax.plot(df.loc[mask, "time"], error[mask],
                        color=COLORS[ctrl],
                        linewidth=1.0 if ctrl == CTRL_B else 0.8,
                        linestyle="-",
                        zorder=3 if ctrl == CTRL_D else 2,
                        label=LABELS[ctrl])
                if row == 0:
                    ax.set_title(LABELS[ctrl], pad=2, fontweight="bold")
                ax.set_ylim(*ylim)
                ax.set_xlim(15, 85)
                ax.set_xticks([20, 40, 60, 80])
                if row == len(WIND_CONDITIONS) - 1:
                    ax.get_xticklabels()[0].set_ha("left")
                    ax.get_xticklabels()[-1].set_ha("right")
                ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
                ax.grid(True)
                ax.tick_params(
                    axis="y", left=method_col == 0, labelleft=method_col == 0
                )
                ax.tick_params(
                    axis="x", labelbottom=row == len(WIND_CONDITIONS) - 1
                )

        fig.subplots_adjust(
            left=0.105,
            right=0.997,
            top=1.0 - 0.17 / single_column_height_in,
            bottom=0.51 / single_column_height_in,
        )
        content_left = axes[0, 0].get_position().x0
        content_right = axes[0, 1].get_position().x1
        content_top = axes[0, 0].get_position().y1
        content_bottom = axes[-1, 0].get_position().y0
        content_center_x = (content_left + content_right) / 2
        content_center_y = (content_top + content_bottom) / 2
        fig.text(
            0.02,
            content_center_y,
            "Horizontal Cross-Track Error [cm]",
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
            wrap=False,
        )
        fig.supxlabel(
            "Time [s]",
            x=content_center_x,
            y=0.015,
            ha="center",
            fontweight="bold",
        )
        if with_summary:
            _add_distribution_summary(summary_ax, data, ylim)
        suffix = "_summary" if with_summary else ""
        out_path = os.path.join(
            FIGURES_DIR, f"online_tracking_triplet_vs_no_triplet{suffix}.pdf"
        )
        fig.canvas.draw()
        tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        bottom_crop = max(0.0, tight_bbox.y0 - 0.015)
        export_bbox = Bbox.from_bounds(
            0.0,
            bottom_crop,
            fig.get_figwidth(),
            fig.get_figheight() - bottom_crop,
        )
        fig.savefig(out_path, dpi=300, bbox_inches=export_bbox)
        plt.close(fig)
        print(f"Figure saved: {out_path}")
    _export_mean_errors(data)
    _print_rmse_summary(rmse_stats)


def _export_mean_errors(data):
    """Mean horizontal cross-track error [m] over each selected full log."""
    rows = []
    for wind_tag, wind_label in WIND_CONDITIONS:
        row = {"wind_condition": wind_tag,
               "wind_speed_m_s": wind_label.replace(r"$\pm$", "±")}
        for ctrl in (CTRL_B, CTRL_D):
            df = data[ctrl].get(wind_tag)
            row[f"{ctrl}_mean_horizontal_error_m"] = (
                df["cross_track_error_m"].mean() if df is not None else np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    # path = os.path.join(
    #     FIGURES_DIR, "online_tracking_triplet_vs_no_triplet_mean_horizontal_error.csv"
    #  )
    # table.to_csv(path, index=False, float_format="%.6f")
    print(
        "Mean horizontal cross-track error [m], selected full-flight traces:\n"
        f"{table.to_string(index=False)}"
    )
    # print(f"CSV saved: {path}")


def _print_rmse_summary(rmse_stats):
    """Print the same cross-track RMSE statistics used by Fig. 1."""
    print("\nCross-track RMSE [cm] over 15–85 s (Fig. 1 method)")
    print(f"  {'Controller':<12} {'Wind':<10} {'Mean RMSE':>12} {'95% CI [low, high]':>23} {'n':>5}")
    for ctrl in (CTRL_D, CTRL_B):
        for wind_tag, _ in WIND_CONDITIONS:
            stats = rmse_stats[ctrl].get(wind_tag)
            if stats is None:
                print(f"  {ctrl:<12} {wind_tag:<10} {'N/A':>12} {'N/A':>23} {0:>5}")
            else:
                ci_low = stats["mean"] - stats["ci95"]
                ci_high = stats["mean"] + stats["ci95"]
                print(
                    f"  {ctrl:<12} {wind_tag:<10} {stats['mean']:>12.2f} "
                    f"[{ci_low:.2f}, {ci_high:.2f}]{stats['n']:>5}"
                )


def _add_distribution_summary(ax, data, ylim):
    """Describe within-flight variability; whiskers are not confidence intervals."""
    for index, (wind_tag, _) in enumerate(WIND_CONDITIONS):
        for offset, ctrl in ((-0.13, CTRL_D), (0.13, CTRL_B)):
            if wind_tag not in data[ctrl]:
                continue
            e = data[ctrl][wind_tag]["cross_track_error_cm"]
            q05, q25, q50, q75, q95 = np.quantile(e, [.05, .25, .5, .75, .95])
            x = index + offset
            ax.plot([x, x], [q05, q95], color=COLORS[ctrl], lw=0.8)
            ax.plot([x, x], [q25, q75], color=COLORS[ctrl], lw=4, solid_capstyle="butt")
            ax.plot(x, q50, "o", color="white", markeredgecolor=COLORS[ctrl], ms=3)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(5), [label for _, label in WIND_CONDITIONS])
    ax.set_ylabel("Horizontal cross-track error [cm]", fontweight="bold")
    ax.set_xlabel("Wind Speed [m/s]", fontweight="bold", labelpad=2)
    ax.grid(axis="y")
    ax.set_title("Within-flight distribution: median, 25–75% (thick), 5–95% (thin)",
                 pad=4)


if __name__ == "__main__":
    compare_online()
