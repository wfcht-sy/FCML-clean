# FCML: Offline Training & Online Adaptive Control Framework

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_20.04%20%7C%2022.04-orange)
![PX4](https://img.shields.io/badge/PX4-v1.15.0-beta1-623-g2fd4150-green)

FCML is a flight-control research codebase for learning disturbance-aware control policies, comparing them against classical baselines, and visualizing performance under simulated wind disturbances.

## Step-by-Step Reproduction

Run all commands from the repository root unless noted otherwise.

After `setup_env.sh`, install the PyTorch build that matches your CUDA or CPU environment before starting training or online evaluation.

| Step | What to run | What it does | Main output |
|---|---|---|---|
| 1 | `bash setup_system.sh`<br>`bash setup_env.sh` | Install Ubuntu dependencies and create the Conda environment | Ready-to-run Python environment |
| 2 | `bash install_px4.sh` | Install PX4 and pin it to the experiment revision | PX4-Autopilot `v1.15.0-beta1-623-g2fd4150b38` |
| 3 | `bash scripts/extract_logs.sh`<br>`python3 scripts/missions/mission_collect.py`<br>`python3 scripts/alignment/generate_dtw_triplets.py` | Rebuild the local training data from raw logs | `data/processed/`, `data/dtw_triplets/` |
| 4 | `python3 scripts/offline/train_offline_lightning.py`<br>`python3 scripts/offline/train_original_nf_daiml.py` | Train FCML and the Neural-Fly / DAIML baseline | `models/fcml/*.pth`, `results/training/` |
| 5 | `bash scripts/run_evaluations_mission.sh`<br>`bash scripts/run_notriplet_eval.sh`<br>`bash baseline_test/run_mission_baseline.sh`<br>`bash baseline_test/run_baseline_only.sh` | Regenerate the online evaluation logs | `results/evaluation/*.csv` |
| 6 | `python3 scripts/evaluation/plot_comparison_mission.py`<br>`python3 scripts/evaluation/compare_online_triplet_vs_mse.py`<br>`python3 scripts/evaluation/export_rmse_table.py`<br>`python3 scripts/evaluation/plot_backbone_ablation.py`<br>`python3 scripts/evaluation/plot_tsne_astar.py`<br>`python3 scripts/evaluation/simulate_Ki_sweep.py`<br>`python3 scripts/evaluation/plot_Ki_sweep.py`<br>`python3 scripts/evaluation/plot_training_curve.py`<br>`python3 scripts/evaluation/plot_fast_verify.py` | Generate figures and tables | `figures/`, `results/tables/` |

## Environment

- Ubuntu 20.04 / 22.04 LTS
- Python 3.9
- Gazebo 11
- PX4-Autopilot `main@2fd4150b389b0bac3812d577be0db70b3360587f`
- Git only, no Git LFS

Reference PX4 revision:

```bash
git describe --always --tags
# v1.15.0-beta1-623-g2fd4150b38
git log -1 --oneline
# 2fd4150b38 differential: Add stabilized and position mode (#23669)
```

## Repository Layout

```text
FCML-clean
|-- config.py                           # Global paths, experiment settings, and PX4 checkout discovery
|-- environment.yml                     # Conda environment specification
|-- setup_system.sh                     # Install Ubuntu system-level dependencies
|-- setup_env.sh                        # Create and configure the Conda environment
|-- install_px4.sh                      # Install PX4 v1.15.0-beta1 at commit 2fd4150b...
|-- docs/
|   |-- online_control_architecture.md  # Online control pipeline overview
|   |-- px4_wind_plugin_setup.md        # PX4 wind-plugin placement and setup notes
|   \-- px4_wind_reference/             # Reference PX4 wind-plugin files copied into PX4
|
|-- data/
|   |-- raw_ulgs/                       # [data] raw .ulg flight logs
|   |-- processed/                      # [data] extracted flight-state CSVs
|   \-- dtw_triplets/                   # [data] DTW triplet samples for metric learning
|-- models/
|   |-- fcml/                           # [data] FCML / baseline checkpoints
|   \-- tsne/                           # [data] t-SNE checkpoints
|-- figures/                            # [output] generated plots and figures
|-- results/
|   |-- evaluation/                     # [output] curated online evaluation CSVs and Ki sweep JSON
|   |-- tables/                         # [output] exported CSVs used in paper tables
|   \-- training/                       # [output] offline training logs and ablation artifacts
|
|-- baseline_test/
|   |-- baseline_flight_30s.py          # Short direct-control baseline
|   |-- baseline_mission_flight.py      # Baseline mission controller
|   |-- plot_baseline_only.py           # Plot baseline-only results
|   |-- run_baseline_only.sh            # Run the 30 s baseline evaluation
|   |-- run_mission_baseline.sh         # Run mission baseline evaluation
|   \-- run_mission_eval_and_plot.sh    # Run baseline evaluation and plotting
|
\-- scripts/
    |-- extract_logs.sh                 # Batch extract CSV topics from .ulg logs
    |-- auto_collect_split.sh           # Collect and split raw logs from PX4 SITL missions
    |-- run_evaluations_mission.sh      # Run 5-controller online mission comparison
    |-- run_notriplet_eval.sh           # Run the NoTriplet online ablation
    |-- run_quick_test.sh               # Run a fast smoke test under one wind setting
    |-- setup_px4_wind_plugin_env.sh    # Copy PX4 wind-plugin files and logger overrides
    |-- set_wind.sh                     # Set Gazebo wind parameters
    |-- alignment/
    |   \-- generate_dtw_triplets.py    # Build the DTW triplet training set
    |-- evaluation/
    |   |-- compare_online_triplet_vs_mse.py  # Compare Triplet vs MSE
    |   |-- export_rmse_table.py              # Export RMSE summary tables
    |   |-- plot_backbone_ablation.py         # Plot backbone ablation figures
    |   |-- plot_comparison_mission.py        # Plot online mission comparison results
    |   |-- plot_fast_verify.py               # Plot fast verification results
    |   |-- plot_Ki_sweep.py                  # Plot Ki sweep results
    |   |-- plot_training_curve.py            # Plot offline convergence curves
    |   |-- plot_tsne_astar.py                # Plot t-SNE evolution
    |   \-- simulate_Ki_sweep.py              # Run Ki sweep simulation
    |-- missions/
    |   |-- kinematic_smoother.py             # Motion smoothing utilities
    |   |-- mission_collect.py                # Convert extracted logs into processed CSVs
    |   |-- mission_fly_random.py             # Random wind disturbance mission
    |   |-- mission_fly_single.py             # Single-condition mission
    |   |-- online_mission_compare.py         # Multi-controller online comparison
    |   |-- online_mission_fast_verify.py     # Fast verification mission
    |   \-- virtual_navigator.py              # Mission navigation helpers
    |-- offline/
    |   |-- models.py                         # Model definitions
    |   |-- run_ablations.py                  # Batch offline ablation runner
    |   |-- run_backbone_ablation.py          # Backbone/loss ablation runner
    |   |-- train_offline_lightning.py        # Main FCML training entrypoint
    |   |-- train_offline_tsne.py             # Train t-SNE feature export model
    |   \-- train_original_nf_daiml.py        # Train Neural-Fly / DAIML baseline
    \-- tests/
        |-- test_model_load.py                # Sanity check for model loading
        \-- test_refactor.py                  # Regression tests for refactors
```

## Evaluation Reference Data

`results/evaluation/` is committed on purpose so the public repo includes a compact reference set for the main plots and tables.

- It was generated by `scripts/run_evaluations_mission.sh`, `scripts/run_notriplet_eval.sh`, and the baseline mission scripts.
- The curated set is about 45 MB.
- The committed files are `eval_data_VirtualMission_*.csv` and `Ki_sweep_results.json`.

## Paths and Configuration

`config.py` resolves every internal path relative to the directory that contains `config.py`, so you can unzip the repository anywhere and still run the scripts.

- If PX4 is not located at `~/PX4-Autopilot`, set `PX4_DIR` manually:

```bash
export PX4_DIR=/your/path/to/PX4-Autopilot
```

- All commands above assume the current working directory is the repository root.
- `scripts/*` wrappers resolve their own paths, so they remain runnable even if you launch them from a shell that started elsewhere.
- Some older local worktrees may still contain legacy directories such as `raw_logs/`, `checkpoints/`, `eval_results/`, and `training_results/`. The current canonical layout is `data/`, `models/`, and `results/`.

## PX4 Wind Plugin Setup

FCML keeps the PX4 wind-plugin reference files under `docs/px4_wind_reference/`
and provides a one-step helper script:

```bash
export PX4_DIR=/path/to/PX4-Autopilot
bash scripts/setup_px4_wind_plugin_env.sh "$PX4_DIR"
```

The script copies the four PX4 wind-plugin files into the expected PX4
locations, writes
`build/px4_sitl_default/rootfs/log/logger_topics.txt` with the same full-rate
logger-topic override used by `scripts/auto_collect_split.sh`, and verifies the
copied plugin/world/logger settings.

Detailed file placement notes are documented in
`docs/px4_wind_plugin_setup.md`.

Note: the logger-topic override changes PX4 log recording intervals. It does
not change Gazebo's wind publish rate. The wind publish rate remains defined in
`windy.world`.

## Experiments

| Experiment | Script |
|---|---|
| Backbone ablation | `python3 scripts/offline/run_backbone_ablation.py` |
| t-SNE evolution | `python3 scripts/evaluation/plot_tsne_astar.py` |
| Mission comparison | `python3 scripts/evaluation/plot_comparison_mission.py` |
| Triplet vs MSE | `python3 scripts/evaluation/compare_online_triplet_vs_mse.py` |
| Ki sweep | `python3 scripts/evaluation/simulate_Ki_sweep.py` then `python3 scripts/evaluation/plot_Ki_sweep.py` |
| RMSE table | `python3 scripts/evaluation/export_rmse_table.py` |

## Notes

- `install_px4.sh` pins PX4 to the exact experiment commit.
- `NF_MODEL_PATH` points to `models/fcml/neural_fly_daiml_best.pth`.
- The repository does not use Git LFS.
