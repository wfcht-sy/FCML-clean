#!/usr/bin/env python3
"""
Fig 1 — Cross-Track RMSE grouped bar chart (batch mode).

Reads *multiple* runs per (controller, wind) combination from
``results/evaluation/normal/<wind>/``, computes cross-track RMSE for each
run, then aggregates into mean ± std and mean ± 95 % CI.

Outputs
-------
- ``cross_track_rmse_by_controller_std.pdf``  — mean ± sample standard deviation
- ``cross_track_rmse_by_controller_ci95.pdf`` — mean ± 95 % confidence interval
- A text summary table printed to stdout.
"""

import os
import sys
from joblib import Parallel, delayed
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _plot_utils import (
    CONTROLLERS, WIND_CONDITIONS, COLORS, LABELS,
    FIGURES_DIR, SINGLE_COLUMN_WIDTH_IN,
    setup_plot_style, ref_trajectory, compute_rmse_stats,
)

setup_plot_style(1.0)


# ---------------------------------------------------------------------------
# Aggregate RMSE statistics across all controllers & winds
# ---------------------------------------------------------------------------

def _compute_rmse_task(task_index, wind_key, ctrl, ref_x, ref_y):
    """Run one RMSE task and return its index for ordered reconstruction."""
    stats = compute_rmse_stats(wind_key, ctrl, ref_x, ref_y)
    return task_index, ctrl, stats


def aggregate_rmse_stats(ref_x, ref_y, n_jobs=-1):
    """Compute all combinations in parallel while preserving existing order.

    Results are consumed as soon as each worker finishes so the progress bar
    reflects completed work rather than waiting for an earlier slow task.
    """
    rmse_stats = {ctrl: [] for ctrl in CONTROLLERS}
    wind_items = list(WIND_CONDITIONS.items())
    wind_labels = [wind_label for _, wind_label in wind_items]
    tasks = [
        (task_index, wind_key, ctrl)
        for task_index, (wind_key, ctrl) in enumerate(
            (wind_key, ctrl)
            for wind_key, _ in wind_items
            for ctrl in CONTROLLERS
        )
    ]
    if not tasks:
        return rmse_stats, wind_labels

    completed_results = Parallel(
        n_jobs=n_jobs,
        prefer='threads',
        return_as='generator_unordered',
        batch_size=1,
    )(
        delayed(_compute_rmse_task)(
            task_index, wind_key, ctrl, ref_x, ref_y
        )
        for task_index, wind_key, ctrl in tasks
    )

    stats_by_task = [None] * len(tasks)
    for task_index, ctrl, stats in tqdm(
        completed_results,
        total=len(tasks),
        desc='Computing RMSE statistics',
        unit='task',
    ):
        stats_by_task[task_index] = (ctrl, stats)

    # Reconstruct the original wind-major/controller-minor order.  The
    # unordered generator above only affects completion/reporting order.
    for task_index, _, _ in tasks:
        ctrl, stats = stats_by_task[task_index]
        rmse_stats[ctrl].append(stats)  # None if no data
    return rmse_stats, wind_labels


# ---------------------------------------------------------------------------
# Print text table
# ---------------------------------------------------------------------------

def print_rmse_summary(rmse_stats, wind_labels):
    """Print a formatted summary table of RMSE statistics to stdout."""
    sep = '=' * 100
    print('\n' + sep)
    print('Cross-Track RMSE Summary  [cm]  —  mean ± std  (95 % CI)  [n runs]')
    print(sep)

    header = f"{'Controller':<16}"
    for w in wind_labels:
        header += f" {w:>20}"
    print(header)
    print('-' * len(header))

    for ctrl in CONTROLLERS:
        row = f'{LABELS.get(ctrl, ctrl):<16}'
        for stats in rmse_stats[ctrl]:
            if stats is None:
                row += f' {"N/A":>20}'
            else:
                cell = f'{stats["mean"]:.2f}±{stats["std"]:.2f} ({stats["ci95"]:.2f}) [{stats["n"]}]'
                row += f' {cell:>20}'
        print(row)

    print(sep + '\n')

    # Also print a compact LaTeX-style table
    print('--- LaTeX-friendly mean ± std ---')
    for ctrl in CONTROLLERS:
        vals = []
        for stats in rmse_stats[ctrl]:
            if stats is None:
                vals.append('N/A')
            else:
                vals.append(f'{stats["mean"]:.1f}$\\pm${stats["std"]:.1f}')
        print(f'{LABELS.get(ctrl, ctrl):<22} & ' + ' & '.join(vals) + ' \\\\')
    print()


# ---------------------------------------------------------------------------
# Bar chart
# ---------------------------------------------------------------------------

def plot_rmse_bar(rmse_stats, wind_labels, error_mode='std'):
    """Draw the grouped bar chart.

    Parameters
    ----------
    error_mode : str
        ``'std'`` for sample-standard-deviation error bars,
        ``'ci95'`` for 95 % confidence-interval half-width.
    """
    n_ctrl = len(CONTROLLERS)
    n_wind = len(wind_labels)
    x = np.arange(n_wind)
    width = 0.15

    fig, ax = plt.subplots(
        figsize=(SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_WIDTH_IN * 0.75),
        dpi=300,
    )

    for i, ctrl in enumerate(CONTROLLERS):
        means = []
        errs = []
        for stats in rmse_stats[ctrl]:
            if stats is None:
                means.append(0.0)
                errs.append(0.0)
            else:
                means.append(stats['mean'])
                errs.append(stats['ci95'] if error_mode == 'ci95' else stats['std'])

        offset = (i - (n_ctrl - 1) / 2) * width
        ax.bar(
            x + offset, means, width,
            yerr=errs,
            label=LABELS.get(ctrl, ctrl),
            color=COLORS.get(ctrl, '#000000'),
            edgecolor='black',
            linewidth=1.2,
            capsize=0,
            zorder=3,
        )
    ax.set_xlabel(
        'Wind Speed [m/s]',
        fontweight='bold'
    )
    ax.set_ylabel(
        'Cross-Track RMSE [cm]',
        fontweight='bold'
    )
    ax.set_xticks(x)
    ax.set_xticklabels(wind_labels)
    ax.set_axisbelow(True)
    ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

    # suffix = ' (95% CI)' if error_mode == 'ci95' else ' (Mean ± Std)'
    # ax.set_title(f'Position Tracking RMSE{suffix}', fontweight='bold')

    # Keep the legend outside the axes and span the complete figure width.
    # Anchor the legend to the complete figure rather than to the axes.  The
    # four-value anchor and ``mode='expand'`` make its layout width equal to
    # the canvas width.
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc='lower left',
        bbox_to_anchor=(0.02, 0.0, 0.98, 0.10),
        bbox_transform=fig.transFigure,
        mode='expand',
        ncol=n_ctrl,
        frameon=False,
        borderaxespad=0.0,
        handlelength=2.0,
        handletextpad=0.5,
        columnspacing=0.6,
    )

    # Derive the bottom margin from the actual legend height.  This keeps the
    # legend outside the axes when the figure height ratio changes.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_height = legend.get_window_extent(renderer).height / fig.bbox.height
    fig.tight_layout(
        pad=0.5,
        rect=[0.0, legend_height, 1.0, 1.0],
    )

    fname = (
        'cross_track_rmse_by_controller_ci95.pdf'
        if error_mode == 'ci95'
        else 'cross_track_rmse_by_controller_std.pdf'
    )
    out_path = os.path.join(FIGURES_DIR, fname)
    fig.savefig(
        out_path,
        # bbox_inches='tight'
    )
    plt.close(fig)
    print(f'  -> Saved {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    ref_x, ref_y = ref_trajectory()
    rmse_stats, wind_labels = aggregate_rmse_stats(ref_x, ref_y)

    print_rmse_summary(rmse_stats, wind_labels)

    print('Generating Mean ± 95% CI bar chart ...')
    plot_rmse_bar(rmse_stats, wind_labels, error_mode='ci95')

    print('Done.')
