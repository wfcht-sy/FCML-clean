#!/usr/bin/env python3
"""
Fig 3 — Disturbance estimation grid (5 wind conditions × 4 controllers).

Each panel compares the estimated disturbance force with the measured force.
One PDF is written for each spatial axis.
"""

import os
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _plot_utils import (
    CONTROLLERS,
    SINGLE_COLUMN_WIDTH_IN,
    DOUBLE_COLUMN_WIDTH_IN,
    FIGURES_DIR,
    LABELS,
    WIND_CONDITIONS_HIGH,
    load_data_old,
    setup_plot_style,
)

WIND_CONDITIONS = WIND_CONDITIONS_HIGH

setup_plot_style()

_FIG3_CTRLS = [ctrl for ctrl in CONTROLLERS if ctrl != 'Baseline']
_REFERENCE_LABEL = 'Measured Residual'
_REFERENCE_STYLE = dict(color='#b0b0b0', linewidth=1.2)

_STYLE = {
    'INDI': dict(color='#1f77b4', linestyle='-', linewidth=1.8, alpha=0.92),
    'L1': dict(color='#9467bd', linestyle='-', linewidth=1.8, alpha=0.93),
    'Neural-Fly': dict(color='#ff7f0e', linestyle='-', linewidth=2.0, alpha=0.93),
    'FCML': dict(color='#2ca02c', linestyle='-', linewidth=2.2, alpha=0.95),
}

_T_LOAD_START = 10.0
_T_LOAD_END = 80.0
_T_DISP_LEN = 60.0
_T_MID = 45.0

_VEHICLE_MASS = 1.5  # kg

# Axis-specific metric ranges preserve detail in X and avoid clipping larger Y
# values while retaining the existing Z scale.
_METRIC_RANGES = {
    'x': (-2.5, 2.5),
    'y': (-3.0, 8.0),
    'z': (-6.0, 6.0),
}
_Y_ROW_PADDING = 0.04
_Y_TICK_MAX_INTERVALS = 4
_Y_TICK_STEPS = (1, 2, 5, 10)


@dataclass(frozen=True)
class _Figure3Layout:
    """Manual layout values for the four-column Fig3 grid.

    The title offset is relative to an axes; the remaining position values
    are fractions of the complete figure and can be edited directly.
    """

    left: float = 0.07
    right: float = 0.95
    bottom: float = 0.17
    top: float = 0.95
    height_ratio: float = 1/2
    title_y_offset: float = 0.035
    row_label_x_offset: float = 0.10
    force_label_offset: float = 0.05
    wind_label_offset: float = 0.035
    xlabel_y: float = 0.07
    legend_y: float = 0.0025


_FIG3_LAYOUT = _Figure3Layout(
    bottom=0.17 / 0.688,
    top=1.0 - 0.05 / 0.688,
    height_ratio=0.5 * 0.688,
    xlabel_y=0.07 / 0.688,
    legend_y=0.0025 / 0.688,
)


def _grid_bounds(axes):
    """Return the outer bounds of the axes grid."""
    positions = [ax.get_position() for ax in axes.flat]
    return Bbox.from_extents(
        min(position.x0 for position in positions),
        min(position.y0 for position in positions),
        max(position.x1 for position in positions),
        max(position.y1 for position in positions),
    )


def _load_window(df, col):
    """Return finite samples in the display window, without end padding."""
    if df is None or df.empty or col not in df.columns:
        return np.array([]), np.array([])

    t0 = _T_MID - _T_DISP_LEN / 2
    t1 = _T_MID + _T_DISP_LEN / 2
    mask = (
        (df['time'] >= _T_LOAD_START)
        & (df['time'] <= _T_LOAD_END)
        & (df['time'] >= t0)
        & (df['time'] <= t1)
    )
    values = df.loc[mask, ['time', col]].to_numpy()
    if values.size == 0:
        return np.array([]), np.array([])

    finite = np.isfinite(values).all(axis=1)
    return values[finite, 0], values[finite, 1]


def _load_reference(wind_key, true_col):
    """Load measured force, preferring FCML and falling back to PID."""
    for ctrl in ('FCML', 'Baseline'):
        df = load_data_old(ctrl, wind_key, usecols=('time', true_col))
        t_show, force = _load_window(df, true_col)
        if t_show.size:
            return t_show, force
    return np.array([]), np.array([])


def _load_estimate(ctrl, wind_key, est_col):
    """Load one controller's estimated-force trace."""
    df = load_data_old(ctrl, wind_key, usecols=('time', est_col))
    return _load_window(df, est_col)


def _plot_panel(ax, ctrl, ref_t, ref_force, est_t, est_force):
    """Draw traces and return the first legend handle for each label."""
    legend_handles = {}
    if ref_t.size:
        reference_line, = ax.plot(
            ref_t,
            ref_force,
            label=_REFERENCE_LABEL,
            zorder=1,
            **_REFERENCE_STYLE,
        )
        legend_handles[_REFERENCE_LABEL] = reference_line
    if est_t.size:
        estimate_line, = ax.plot(
            est_t,
            est_force,
            label=LABELS[ctrl],
            zorder=2,
            **_STYLE[ctrl],
        )
        legend_handles[LABELS[ctrl]] = estimate_line
    ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, zorder=0)
    return legend_handles


def _get_panel_ylim(axis, reference_values):
    """Return a Y-row range from the reference residuals; keep other axes fixed."""
    if axis != 'y' or not reference_values.size:
        return _METRIC_RANGES[axis]

    lower = float(np.min(reference_values))
    upper = float(np.max(reference_values))
    span = max(upper - lower, np.finfo(float).eps)
    padding = _Y_ROW_PADDING * span
    return lower - padding, upper + padding


def _configure_panel(ax, ctrl, wind_key, row, column, n_winds, layout, ylim):
    """Apply titles, outer labels, ticks, limits, and force scale."""
    if row == 0:
        ax.set_title(
            LABELS[ctrl],
            y=1.0 + layout.title_y_offset,
            pad=0,
            fontweight='bold',
        )

    if column == len(_FIG3_CTRLS) - 1:
        ax.set_ylabel(
            WIND_CONDITIONS[wind_key],
            rotation=270,
            labelpad=0,
            fontweight='bold',
        )
        ax.yaxis.set_label_position('right')
        ax.yaxis.set_label_coords(
            1.0 + layout.row_label_x_offset,
            0.5,
        )

    is_bottom_row = row == n_winds - 1
    is_left_column = column == 0
    ax.tick_params(
        axis='x',
        which='both',
        top=False,
        bottom=is_bottom_row,
        labeltop=False,
        labelbottom=is_bottom_row,
    )
    ax.tick_params(
        axis='y',
        which='both',
        left=is_left_column,
        right=False,
        labelleft=is_left_column,
        labelright=False,
    )
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(
        MaxNLocator(
            nbins=_Y_TICK_MAX_INTERVALS,
            integer=True,
            steps=_Y_TICK_STEPS,
        )
    )


def _add_shared_labels(fig, axes, axis, layout):
    """Add Fig2-style force and wind labels around the complete grid."""
    grid = _grid_bounds(axes)
    center = (grid.y0 + grid.y1) / 2.0
    fig.supylabel(
        f'{axis.upper()}-Axis Residual [m/s^2]',
        x=grid.x0 - layout.force_label_offset,
        y=center,
        fontweight='bold',
    )
    fig.text(
        grid.x1 + layout.wind_label_offset,
        center,
        'Wind Speed [m/s]',
        rotation=270,
        ha='center',
        va='center',
        fontweight='bold',
    )


def _add_bottom_labels(fig, layout, legend_handles):
    """Place the shared x label and legend using explicit figure coordinates."""
    fig.supxlabel('Time [s]', y=layout.xlabel_y, fontweight='bold')
    legend_labels = [_REFERENCE_LABEL] + [
        LABELS[ctrl] for ctrl in _FIG3_CTRLS
    ]
    missing_labels = [
        label for label in legend_labels if label not in legend_handles
    ]
    if missing_labels:
        raise RuntimeError(
            'Cannot build the complete Fig3 legend; missing plotted labels: '
            + ', '.join(missing_labels)
        )
    fig.legend(
        handles=[legend_handles[label] for label in legend_labels],
        loc='lower center',
        bbox_to_anchor=(0.5, layout.legend_y),
        ncol=len(legend_labels),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
        columnspacing=1.0,
    )


def plot_disturbance_estimation_grid(axis='x', figsize=None):
    """Generate the disturbance-estimation grid for one spatial axis."""
    if axis not in _METRIC_RANGES:
        raise ValueError(f'Unknown force axis: {axis!r}')

    winds = list(WIND_CONDITIONS.keys())
    n_winds = len(winds)
    layout = _FIG3_LAYOUT
    if figsize is None:
        figsize = (
            DOUBLE_COLUMN_WIDTH_IN,
            DOUBLE_COLUMN_WIDTH_IN * layout.height_ratio,
        )

    true_col = f'f_true_{axis}'
    est_col = f'f_est_{axis}'
    fig, axes = plt.subplots(
        nrows=n_winds,
        ncols=len(_FIG3_CTRLS),
        figsize=figsize,
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    fig.subplots_adjust(
        left=layout.left,
        right=layout.right,
        bottom=layout.bottom,
        top=layout.top,
        wspace=0.0,
        hspace=0.0,
    )

    time_min, time_max = np.inf, -np.inf
    legend_handles = {}
    for row, wind_key in enumerate(winds):
        ref_t, ref_force = _load_reference(wind_key, true_col)
        ref_metric = ref_force / _VEHICLE_MASS
        row_ylim = _get_panel_ylim(axis, ref_metric)
        for column, ctrl in enumerate(_FIG3_CTRLS):
            est_t, est_force = _load_estimate(ctrl, wind_key, est_col)
            ax = axes[row, column]
            panel_handles = _plot_panel(
                ax,
                ctrl,
                ref_t,
                ref_metric,
                est_t,
                est_force / _VEHICLE_MASS,
            )
            for label, handle in panel_handles.items():
                legend_handles.setdefault(label, handle)
            _configure_panel(
                ax,
                ctrl,
                wind_key,
                row,
                column,
                n_winds,
                layout,
                row_ylim,
            )
            for times in (ref_t, est_t):
                if times.size:
                    time_min = min(time_min, times[0])
                    time_max = max(time_max, times[-1])

    if not np.isfinite([time_min, time_max]).all():
        time_min = _T_MID - _T_DISP_LEN / 2
        time_max = _T_MID + _T_DISP_LEN / 2
    for ax in axes.flat:
        ax.set_xlim(time_min, time_max)
        ax.margins(x=0)

    _add_shared_labels(fig, axes, axis, layout)
    _add_bottom_labels(fig, layout, legend_handles)

    out_path = os.path.join(FIGURES_DIR, f'disturbance_estimation_grid_{axis}.pdf')
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  -> Saved {out_path}')


if __name__ == '__main__':
    for axis_name in ('x', 'y', 'z'):
        print(f'Generating disturbance estimation grid ({axis_name.upper()}-axis) ...')
        plot_disturbance_estimation_grid(axis_name)
    print('Done.')
