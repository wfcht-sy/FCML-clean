#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

if ! command -v conda >/dev/null 2>&1; then
    echo "[ERROR] conda is required to run the paper figure pipeline." >&2
    exit 1
fi

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate fcml

run_plot() {
    echo
    echo "============================================================"
    echo "  Running: $*"
    echo "============================================================"
    python "$@"
}

echo "Generating paper figures from existing evaluation/training artifacts."

# Ki sweep → figures/ki_sweep_cross_track_rmse.pdf
run_plot scripts/evaluation/plot_ki_sweep_cross_track_rmse.py

# Default target is the requested PID/FCML normal-vs-attack figure.
bash scripts/evaluation/plot_cross_track_rmse_normal_vs_attack_pid_fcml.sh

# Cross-track, trajectory, and disturbance PDFs.
run_plot scripts/evaluation/plot_cross_track_rmse_by_controller.py
run_plot scripts/evaluation/plot_trajectory_tracking_error_grid.py
run_plot scripts/evaluation/plot_disturbance_estimation_grid.py

# Online Triplet vs. No-Triplet comparison.
run_plot scripts/evaluation/plot_online_tracking_triplet_vs_no_triplet.py

# Archived t-SNE training panels.
run_plot scripts/evaluation/plot_tsne_training_evolution.py

# Six-fold validation/mechanism comparison.
run_plot scripts/evaluation/plot_validation_mse_mechanism_comparison.py

echo
echo "Paper figure generation completed. Outputs are under: $PROJECT_ROOT/figures"
