#!/usr/bin/env python3
"""
Fig 2 — Trajectory tracking grid (5 wind conditions × 5 controllers).

Each panel shows the flown XY trajectory colour-coded by cross-track error
against the figure-8 reference path (black dashed).  Data is read from
``results/evaluation/normal_old/`` (single-run legacy format).

Output
------
- ``trajectory_tracking_error_grid.pdf``
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _plot_utils import (
    CONTROLLERS, LABELS, WIND_CONDITIONS_HIGH, FIGURES_DIR,
    DOUBLE_COLUMN_WIDTH_IN,
    setup_plot_style, load_data_old,
)

WIND_CONDITIONS = WIND_CONDITIONS_HIGH
setup_plot_style()

# ---------------------------------------------------------------------------
# Reference (one loop for visual clarity)
# ---------------------------------------------------------------------------
_THETA_REF = np.linspace(0, 2 * np.pi, 500)
_REF_X = 4.0 * np.sin(_THETA_REF)
_REF_Y = 4.0 * np.sin(_THETA_REF) * np.cos(_THETA_REF)
_TRAJECTORY_USECOLS = ('time', 'p_x', 'p_y')
_TRAJECTORY_TIME_WINDOW = (15.0, 85.0)


@dataclass(frozen=True)
class _Figure2Layout:
    """Manual layout values for the Fig2 grid."""

    left: float = 0.05
    right: float = 0.95
    bottom: float = 0.19 / 0.692
    top: float = 1.0 - 0.04 / 0.692
    height_ratio: float = 0.6 * 0.692
    title_y_offset: float = 0.02
    row_label_x_offset: float = 0.10
    east_label_offset: float = 0.12
    wind_label_offset: float = 0.04
    north_tick_gap: float = 0.005 / 0.692
    colorbar_gap: float = 0.009 / 0.692
    colorbar_height: float = 0.018 / 0.692
    edge_margin: float = 0.005


_FIG2_LAYOUT = _Figure2Layout()

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _grid_bounds(axes):
    """Return the outer bounds of a rectangular axes grid."""
    positions = [ax.get_position() for ax in axes.flat]
    return Bbox.from_extents(
        min(position.x0 for position in positions),
        min(position.y0 for position in positions),
        max(position.x1 for position in positions),
        max(position.y1 for position in positions),
    )


def _figure_bbox(fig, artist):
    """Return an artist's rendered bounding box in figure coordinates."""
    renderer = fig.canvas.get_renderer()
    return artist.get_window_extent(renderer).transformed(
        fig.transFigure.inverted()
    )


def _draw_reference_and_trajectory(ax, ctrl, wind_key, cmap, norm):
    """Draw one reference path and, when available, its measured trajectory."""
    ax.plot(
        _REF_X,
        _REF_Y,
        color='black',
        linestyle='--',
        linewidth=1.5,
        alpha=0.9,
        zorder=1,
    )

    df = load_data_old(ctrl, wind_key, usecols=_TRAJECTORY_USECOLS)
    if df is None or df.empty:
        return

    t_start, t_end = _TRAJECTORY_TIME_WINDOW
    df_steady = df[(df['time'] >= t_start) & (df['time'] <= t_end)]
    if df_steady.empty:
        return

    err_cm = np.clip(_cross_track_errors(df_steady), 1.0, 50.0)
    points = np.column_stack((df_steady['p_x'].values, df_steady['p_y'].values))
    segments = np.stack((points[:-1], points[1:]), axis=1)

    trajectory = LineCollection(segments, cmap=cmap, norm=norm, zorder=2)
    trajectory.set_array(err_cm[:-1])
    trajectory.set_linewidth(1.5)
    ax.add_collection(trajectory)


def _configure_panel(ax, ctrl, wind_key, row, column, n_ctrl, n_winds, layout):
    """Apply titles, outer labels, ticks, and limits to one grid panel."""
    if row == 0:
        ax.set_title(
            LABELS[ctrl],
            y=1.0 + layout.title_y_offset,
            pad=0,
            fontweight='bold',
        )

    if column == n_ctrl - 1:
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
        axis='x', which='both',
        top=False,
        bottom=is_bottom_row,
        labeltop=False,
        labelbottom=is_bottom_row,
    )
    ax.tick_params(
        axis='y', which='both',
        left=is_left_column,
        right=False,
        labelleft=is_left_column,
        labelright=False,
    )
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-2.75, 2.75)

def _cross_track_errors(df_steady):
    """Return cross-track error [cm] for every steady-state position sample."""
    pts = np.vstack((df_steady['p_x'].values, df_steady['p_y'].values)).T
    ref_pts = np.vstack((_REF_X, _REF_Y)).T
    distances = np.min(
        np.linalg.norm(pts[:, np.newaxis, :] - ref_pts[np.newaxis, :, :], axis=2),
        axis=1,
    )
    return distances * 100.0


def _add_shared_labels(fig, axes, layout):
    """Add figure-level labels and keep their rendered boxes on the page."""
    grid_bounds = _grid_bounds(axes)
    grid_center = (grid_bounds.y0 + grid_bounds.y1) / 2.0

    east_label = fig.supylabel(
        'East (Y) [m]',
        x=grid_bounds.x0 - layout.east_label_offset,
        y=grid_center,
        fontweight='bold',
    )
    wind_label = fig.text(
        grid_bounds.x1 + layout.wind_label_offset,
        grid_center,
        'Wind Speed [m/s]',
        rotation=270,
        ha='center',
        va='center',
        fontweight='bold',
    )

    fig.canvas.draw()
    east_bbox = _figure_bbox(fig, east_label)
    if east_bbox.x0 < layout.edge_margin:
        east_label.set_x(
            east_label.get_position()[0]
            + layout.edge_margin
            - east_bbox.x0
        )

    wind_bbox = _figure_bbox(fig, wind_label)
    if wind_bbox.x1 > 1.0 - layout.edge_margin:
        wind_label.set_x(
            wind_label.get_position()[0]
            - wind_bbox.x1
            + 1.0
            - layout.edge_margin
        )

    return grid_bounds


def _bottom_tick_y(fig, ax, default):
    """Return the lowest rendered y-coordinate of visible x tick labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure_bbox = fig.transFigure.inverted()
    tick_boxes = [
        tick.get_window_extent(renderer).transformed(figure_bbox)
        for tick in ax.get_xticklabels()
        if tick.get_visible() and tick.get_text()
    ]
    return min((box.y0 for box in tick_boxes), default=default)


def _add_north_label(fig, bottom_axis, grid_bottom, layout):
    """Place the shared North label below the actual bottom tick labels."""
    tick_bottom = _bottom_tick_y(fig, bottom_axis, grid_bottom)
    north_label = fig.supxlabel(
        'North (X) [m]',
        y=0.0,
        fontweight='bold',
    )
    fig.canvas.draw()
    north_bbox = _figure_bbox(fig, north_label)
    north_label.set_y(
        tick_bottom - north_bbox.height - layout.north_tick_gap,
    )
    return north_label


def _add_tracking_colorbar(fig, cmap, norm, grid_bounds, north_label, layout):
    """Add the shared, thin tracking-error colour bar below the North label."""
    fig.canvas.draw()
    north_bbox = _figure_bbox(fig, north_label)
    colorbar_y = north_bbox.y0 - layout.colorbar_gap - layout.colorbar_height

    colorbar_ax = fig.add_axes([
        grid_bounds.x0,
        colorbar_y,
        grid_bounds.width,
        layout.colorbar_height,
    ])
    scalar_mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    scalar_mappable.set_array([])
    colorbar = fig.colorbar(
        scalar_mappable,
        cax=colorbar_ax,
        orientation='horizontal',
        ticks=[1, 3, 10, 30, 50],
    )
    colorbar.set_ticks([1, 3, 10, 30, 50])
    colorbar.set_ticklabels(['1', '3', '10', '30', '>50'])
    colorbar.set_label('Tracking error [cm]', labelpad=0, fontweight='bold')


# ---------------------------------------------------------------------------
# Main plotting
# ---------------------------------------------------------------------------

def plot_trajectory_tracking_error_grid(figsize=None):
    winds = list(WIND_CONDITIONS.keys())
    n_winds = len(winds)
    n_ctrl = len(CONTROLLERS)
    layout = _FIG2_LAYOUT

    if figsize is None:
        figsize = (
            DOUBLE_COLUMN_WIDTH_IN,
            DOUBLE_COLUMN_WIDTH_IN * layout.height_ratio,
        )

    fig, axes = plt.subplots(
        nrows=n_winds, ncols=n_ctrl,
        figsize=figsize,
        sharex=True, sharey=True,
        squeeze=False,
    )

    # Keep the figure height and subplot margins under explicit manual control.
    bottom = layout.bottom

    # Use explicit positions so the panels form a continuous table.  The
    # figure-level labels and colour bar are placed in the reserved margins
    # below, rather than letting constrained_layout insert gaps between axes.
    fig.subplots_adjust(
        left=layout.left,
        right=layout.right,
        bottom=bottom,
        top=layout.top,
        wspace=0.0,
        hspace=0.0,
    )

    cmap = plt.get_cmap('jet')
    norm = mcolors.LogNorm(vmin=1.0, vmax=50.0)

    for i, wind_key in enumerate(winds):
        for j, ctrl in enumerate(CONTROLLERS):
            ax = axes[i, j]
            _draw_reference_and_trajectory(
                ax,
                ctrl,
                wind_key,
                cmap,
                norm,
            )
            _configure_panel(
                ax,
                ctrl,
                wind_key,
                i,
                j,
                n_ctrl,
                n_winds,
                layout,
            )

    grid_bounds = _add_shared_labels(fig, axes, layout)
    north_label = _add_north_label(
        fig,
        axes[-1, 0],
        grid_bounds.y0,
        layout,
    )
    _add_tracking_colorbar(
        fig,
        cmap,
        norm,
        grid_bounds,
        north_label,
        layout,
    )

    out_path = os.path.join(FIGURES_DIR, 'trajectory_tracking_error_grid.pdf')
    fig.savefig(out_path)
    plt.close(fig)
    print(f'  -> Saved {out_path}')


if __name__ == '__main__':
    print('Generating trajectory tracking error grid ...')
    plot_trajectory_tracking_error_grid()
    print('Done.')
