import os

# ---------------------------------------------------------------------------
# Project root  (the directory that contains this config.py)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Data directories
# ---------------------------------------------------------------------------
RAW_LOGS_DIR     = os.path.join(PROJECT_ROOT, "data", "raw_ulgs")
PROCESSED_DIR    = os.path.join(PROJECT_ROOT, "data", "processed")
DTW_DATA_DIR     = os.path.join(PROJECT_ROOT, "data", "dtw_triplets")

# ---------------------------------------------------------------------------
# Model checkpoints
# ---------------------------------------------------------------------------
CHECKPOINTS_DIR  = os.path.join(PROJECT_ROOT, "models", "fcml")
TSNE_CKPT_DIR    = os.path.join(PROJECT_ROOT, "models", "tsne")

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
EVAL_RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "evaluation")
NORMAL_EVAL_DIR  = os.path.join(PROJECT_ROOT, "results", "evaluation", "normal")
TSNE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "evaluation", "tsne")
TRAINING_DIR     = os.path.join(PROJECT_ROOT, "results", "training")
FIGURES_DIR      = os.path.join(PROJECT_ROOT, "figures")

# ---------------------------------------------------------------------------
# Commonly referenced files
# ---------------------------------------------------------------------------
DTW_CSV          = os.path.join(DTW_DATA_DIR, "dtw_triplet_combined_all.csv")
DTW_MANIFEST     = os.path.join(DTW_DATA_DIR, "dtw_alignment_manifest.npz")
FCML_MODEL_PATH  = os.path.join(CHECKPOINTS_DIR, "best_model.pth")
NF_MODEL_PATH    = os.path.join(CHECKPOINTS_DIR, "neural_fly_daiml_best.pth")

# ---------------------------------------------------------------------------
# Flight parameters
# ---------------------------------------------------------------------------
DEFAULT_FLIGHT_ALTITUDE_M = 1.5   # meters above ground (NED: -value)

# ---------------------------------------------------------------------------
# PX4 Autopilot  (override with PX4_DIR environment variable if needed)
# ---------------------------------------------------------------------------
PX4_DIR = os.environ.get(
    "PX4_DIR",
    os.path.join(PROJECT_ROOT, "PX4-Autopilot")
)
