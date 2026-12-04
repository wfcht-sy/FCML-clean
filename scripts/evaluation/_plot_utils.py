"""
Shared plotting utilities for FCML evaluation figures.
Imported by the cross-track, trajectory, and disturbance plotting scripts.
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import font_scalings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config import EVAL_RESULTS_DIR, FIGURES_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONTROLLERS = ['Baseline', 'INDI', 'L1', 'Neural-Fly', 'FCML']

WIND_CONDITIONS = {
    'nowind':     '0',
    '35wind':     '4.2',
    '70wind':     '8.5',
    '70p20sint':  r'8.5$\pm$2.4',
    '100wind':    '12.1',
}

WIND_CONDITIONS_HIGH = {
    '70wind':     '8.5',
    '70p20sint':  r'8.5$\pm$2.4',
    '100wind':    '12.1',
}

COLORS = {
    'Baseline':   '#7f7f7f',
    'INDI':       '#1f77b4',
    'L1':         '#9467bd',
    'Neural-Fly': '#ff7f0e',
    'FCML':       '#2ca02c',
    'NoTriplet':  '#d62728',
}

LABELS = {
    'Baseline':   'PID',
    'INDI':       'INDI',
    'L1':         'L1',
    'Neural-Fly': 'Neural-Fly',
    'FCML':       'FCML',
    'NoTriplet':  'NoTriplet',
}

# Paths for the two data sources
NORMAL_DIR     = os.path.join(EVAL_RESULTS_DIR, 'normal')
NORMAL_OLD_DIR = os.path.join(EVAL_RESULTS_DIR, 'normal_old')

# Figure widths for the target two-column paper layout, in inches.
PAGE_WIDTH_IN = 7.875
COLUMN_WIDTH_IN = PAGE_WIDTH_IN / 2.0
SINGLE_COLUMN_WIDTH_IN = COLUMN_WIDTH_IN
DOUBLE_COLUMN_WIDTH_IN = PAGE_WIDTH_IN

os.makedirs(FIGURES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style setup
# ---------------------------------------------------------------------------

def setup_plot_style(font_scale=1.0):
    """Apply the shared style and scale its default font settings.

    The individual Matplotlib font roles keep their style-defined ratios;
    ``font_scale`` multiplies each role instead of forcing every role to one
    common size.
    """
    warnings.filterwarnings('ignore')
    try:
        plt.style.use('seaborn-v0_8-paper')
    except Exception:
        plt.style.use('ggplot')
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.5
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    base_font_size = plt.rcParams['font.size']
    font_keys = (
        'font.size',
        'axes.labelsize',
        'axes.titlesize',
        'xtick.labelsize',
        'ytick.labelsize',
        'legend.fontsize',
        'figure.titlesize',
    )
    for key in font_keys:
        value = plt.rcParams[key]
        if isinstance(value, (int, float)):
            plt.rcParams[key] = value * font_scale
        elif isinstance(value, str) and value in font_scalings:
            plt.rcParams[key] = (
                base_font_size * font_scalings[value] * font_scale
            )

    # Figure-level axis labels should use the same typography as ordinary
    # axis labels.  Matplotlib otherwise defaults ``supxlabel``/``supylabel``
    # to the larger ``figure.labelsize`` setting.
    plt.rcParams['figure.labelsize'] = plt.rcParams['axes.labelsize']
    plt.rcParams['figure.labelweight'] = plt.rcParams['axes.labelweight']


# ---------------------------------------------------------------------------
# Reference trajectory
# ---------------------------------------------------------------------------

def ref_trajectory(n_pts: int = 2000):
    """Return (ref_x, ref_y) for the figure-8 Lissajous reference path.

    Parameters
    ----------
    n_pts : int
        Number of sample points along the trajectory.

    Returns
    -------
    ref_x : np.ndarray  (n_pts,)
    ref_y : np.ndarray  (n_pts,)
    """
    theta = np.linspace(0, 4 * np.pi, n_pts)
    ref_x = 4.0 * np.sin(theta)
    ref_y = 4.0 * np.sin(theta) * np.cos(theta)
    return ref_x, ref_y


# ---------------------------------------------------------------------------
# Cross-track RMSE
# ---------------------------------------------------------------------------

def calculate_cross_track_errors(df_steady, ref_x, ref_y):
    """Return horizontal cross-track distances [metres] for each sample."""
    pts = np.vstack((df_steady['p_x'].values, df_steady['p_y'].values)).T
    ref_pts = np.vstack((ref_x, ref_y)).T
    # Vectorised nearest-neighbour search
    return np.min(
        np.linalg.norm(pts[:, np.newaxis, :] - ref_pts[np.newaxis, :, :], axis=2),
        axis=1,
    )


def calculate_cross_track_rmse(df_steady, ref_x, ref_y):
    """Compute horizontal cross-track RMSE [metres].

    For each flown point the nearest point on the reference path is found,
    then the RMS of those horizontal distances is returned.
    """
    distances = calculate_cross_track_errors(df_steady, ref_x, ref_y)
    return float(np.sqrt(np.mean(distances ** 2)))


# ---------------------------------------------------------------------------
# Data loaders — old format (Fig 2 & 3)
# ---------------------------------------------------------------------------

# Old-format wind keys include the "online_test_" prefix
_WIND_KEYS_OLD = {
    'nowind':     'online_test_nowind',
    '35wind':     'online_test_35wind',
    '70wind':     'online_test_70wind',
    '70p20sint':  'online_test_70p20sint',
    '100wind':    'online_test_100wind',
}


def load_data_old(ctrl, wind_key, base_dir=None, usecols=None):
    """Load a single CSV in the old naming convention.

    Parameters
    ----------
    ctrl : str
        Controller name (e.g. 'FCML').
    wind_key : str
        Short wind key (e.g. 'nowind').
    base_dir : str or None
        Directory containing the CSV files.  Defaults to ``NORMAL_OLD_DIR``.
    usecols : iterable of str or None
        Optional task-specific CSV columns to load.  ``None`` preserves the
        original behavior and loads all columns.

    Returns
    -------
    pd.DataFrame or None
    """
    if base_dir is None:
        base_dir = NORMAL_OLD_DIR
    wind_long = _WIND_KEYS_OLD[wind_key]
    file_path = os.path.join(base_dir, f'eval_data_VirtualMission_{ctrl}_{wind_long}.csv')
    if os.path.exists(file_path):
        if usecols is None:
            return pd.read_csv(file_path)
        requested = {usecols} if isinstance(usecols, str) else set(usecols)
        return pd.read_csv(file_path, usecols=lambda col: col in requested)
    return None


# ---------------------------------------------------------------------------
# Data loaders — new batch format (Fig 1)
# ---------------------------------------------------------------------------

def load_batch_data(wind_key, ctrl, usecols=None):
    """Load all CSV runs for a given (wind, controller) combination from the
    new batch directory structure.

    Files are expected under ``NORMAL_DIR/<wind_key>/`` with names like
    ``YYYYMMDD_HHMMSS_{ctrl}_{wind_key}.csv``.

    Parameters
    ----------
    wind_key : str
        Short wind key (e.g. 'nowind').
    ctrl : str
        Controller name (e.g. 'FCML').
    usecols : iterable of str or None
        Optional task-specific CSV columns to load.  ``None`` loads all
        columns for backwards compatibility.

    Returns
    -------
    list of pd.DataFrame
        One DataFrame per successful load (may be empty if no files found).
    """
    wind_dir = os.path.join(NORMAL_DIR, wind_key)
    if not os.path.isdir(wind_dir):
        return []

    pattern = os.path.join(wind_dir, f'*_{ctrl}_{wind_key}.csv')
    files = sorted(glob.glob(pattern))
    requested = None if usecols is None else (
        {usecols} if isinstance(usecols, str) else set(usecols)
    )
    dfs = []
    for f in files:
        try:
            if requested is None:
                dfs.append(pd.read_csv(f))
            else:
                dfs.append(pd.read_csv(f, usecols=lambda col: col in requested))
        except Exception:
            continue
    return dfs


def compute_rmse_stats(
    wind_key,
    ctrl,
    ref_x,
    ref_y,
    t_start=15.0,
    t_end=85.0,
    source_paths=None,
):
    """Compute RMSE summary statistics across all batch runs for one
    (wind, controller) combination.

    Parameters
    ----------
    wind_key : str
    ctrl : str
    ref_x, ref_y : np.ndarray
        Reference trajectory points.
    t_start, t_end : float
        Steady-state time window [s].
    source_paths : iterable of str or None
        Optional explicit run files. When omitted, all batch runs are used as
        before; callers can pass a filtered cohort without changing Fig. 1.

    Returns
    -------
    dict with keys ``mean``, ``std``, ``ci95``, ``n``, ``values``,
    or *None* if no valid data was found.
    """
    if source_paths is None:
        dfs = load_batch_data(
            wind_key,
            ctrl,
            usecols=('time', 'p_x', 'p_y'),
        )
    else:
        dfs = []
        for path in source_paths:
            try:
                dfs.append(pd.read_csv(path, usecols=('time', 'p_x', 'p_y')))
            except Exception:
                continue
    rmses = []
    for df in dfs:
        if df is None or df.empty:
            continue
        df_steady = df[(df['time'] >= t_start) & (df['time'] <= t_end)]
        if df_steady.empty:
            continue
        rmse_m = calculate_cross_track_rmse(df_steady, ref_x, ref_y)
        rmses.append(rmse_m * 100.0)  # convert to cm

    if not rmses:
        return None

    arr = np.array(rmses)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))  # sample std
    ci95 = 1.96 * std / np.sqrt(n)    # 95 % confidence interval half-width
    return {'mean': mean, 'std': std, 'ci95': ci95, 'n': n, 'values': arr}
