# FCML: Offline Training & Online Adaptive Control Framework

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_20.04%20%7C%2022.04-orange)
![PX4](https://img.shields.io/badge/PX4-main%402fd4150-green)

FCML is a flight-control research codebase for learning disturbance-aware control policies, comparing them against classical baselines, and visualizing performance under simulated wind disturbances.

## Pipeline Overview

| Stage | What to do | Main outputs |
|---|---|---|
| 1 | Set up Ubuntu, Conda, PX4, and Gazebo | Ready-to-run environment |
| 2 | Collect raw flight logs from PX4 simulations | `raw_logs/*.ulg` |
| 3 | Extract and preprocess logs locally | `processed_data/*.csv` |
| 4 | Build DTW triplets for training | `dtw_triplets_data/*.csv` |
| 5 | Train FCML and baselines | `checkpoints/*.pth`, `training_results/` |
| 6 | Run online mission evaluation | `eval_results/*.csv` |
| 7 | Generate figures and tables | `figures/`, `table_results/` |

## What To Run First

1. Install system dependencies.
2. Install the Python environment.
3. Install PX4 and pin it to the reference commit below.
4. Rebuild local data from `raw_logs/`.
5. Train the models.
6. Run evaluation and plotting.

## Environment

- Ubuntu 20.04 / 22.04 LTS
- Python 3.9
- PX4-Autopilot `main@2fd4150b389b0bac3812d577be0db70b3360587f` (`v1.15.0-beta1-623-g2fd4150b38`)
- Gazebo 11
- Git only, no Git LFS

Reference PX4 revision:

```bash
git describe --always --tags
# v1.15.0-beta1-623-g2fd4150b38
git log -1 --oneline
# 2fd4150b38 differential: Add stabilized and position mode (#23669)
```

## Setup

```bash
bash setup_system.sh
bash setup_env.sh
bash install_px4.sh
```

Then install PyTorch manually for your hardware and verify that `PX4_DIR` points to the correct PX4 checkout.

## Data Rebuild

The repository keeps only raw logs and curated evaluation logs. Rebuild everything else locally in this order:

| Step | Script | Purpose | Input | Output |
|---|---|---|---|---|
| 1 | `scripts/extract_logs.sh` | Extract ULog topics | `raw_logs/*.ulg` | topic CSVs beside each log |
| 2 | `scripts/missions/mission_collect.py` | Convert extracted logs into processed CSVs | extracted topic CSVs | `processed_data/` |
| 3 | `scripts/alignment/generate_dtw_triplets.py` | Build DTW pairs/triplets | `processed_data/` | `dtw_triplets_data/` |
| 4 | `scripts/offline/train_offline_lightning.py` | Train FCML | `dtw_triplets_data/` | `checkpoints/best_model.pth` |
| 5 | `scripts/offline/train_original_nf_daiml.py` | Train Neural-Fly baseline | `processed_data/` | `checkpoints/neural_fly_daiml_best.pth` |

## Directory Guide

### Code

- `config.py`: central path definition; `PROJECT_ROOT` is the directory that contains `config.py`.
- `install_px4.sh`: installs PX4 and checks out the experiment commit.
- `setup_system.sh`: installs OS packages.
- `setup_env.sh`: builds the Conda environment.
- `scripts/extract_logs.sh`: converts `.ulg` files to CSV topic logs.
- `scripts/auto_collect_split.sh`: runs training/test collection and archives logs.
- `scripts/set_wind.sh`: sets Gazebo wind fields.
- `scripts/run_evaluations_mission.sh`: runs the full online comparison sweep.
- `scripts/run_notriplet_eval.sh`: runs the NoTriplet online ablation.
- `scripts/run_quick_test.sh`: quick 35wind smoke test.

### Processing

- `scripts/missions/mission_collect.py`: rebuilds processed 50 Hz training CSVs.
- `scripts/alignment/generate_dtw_triplets.py`: creates DTW triplet training data.
- `scripts/offline/train_offline_lightning.py`: trains the FCML model.
- `scripts/offline/run_backbone_ablation.py`: trains the backbone/loss ablation suite.
- `scripts/offline/run_ablations.py`: runs the broader offline ablation pipeline.
- `scripts/offline/train_original_nf_daiml.py`: trains the Neural-Fly / DAIML baseline.

### Online Evaluation

- `scripts/missions/online_mission_compare.py`: runs the 5-controller virtual mission evaluation.
- `scripts/missions/online_mission_fast_verify.py`: runs the fast verification evaluation.
- `baseline_test/baseline_mission_flight.py`: baseline mission controller.
- `baseline_test/baseline_flight_30s.py`: baseline direct-attitude controller.

### Plotting and Analysis

- `scripts/evaluation/plot_comparison_mission.py`: main mission comparison figures.
- `scripts/evaluation/compare_online_triplet_vs_mse.py`: FCML vs NoTriplet comparison.
- `scripts/evaluation/export_rmse_table.py`: extracts the RMSE table.
- `scripts/evaluation/plot_backbone_ablation.py`: backbone ablation figure.
- `scripts/evaluation/plot_tsne_astar.py`: t-SNE visualization.
- `scripts/evaluation/plot_Ki_sweep.py`: Ki sweep plot.
- `scripts/evaluation/simulate_Ki_sweep.py`: computes Ki sweep metrics.
- `scripts/evaluation/plot_training_curve.py`: training curve plot.
- `scripts/evaluation/plot_fast_verify.py`: fast verification plot.

## Config Path Rule

`config.py` always resolves paths relative to the directory that contains `config.py`, so you can unzip the repository anywhere and still run the scripts.

If you move `PX4-Autopilot` elsewhere, set:

```bash
export PX4_DIR=/your/path/to/PX4-Autopilot
```

## Evaluation Logs

The `eval_results/` folder contains curated reference logs for the public repository.

- These files are generated by `scripts/missions/online_mission_compare.py` and the baseline mission scripts.
- The included set is about 45 MB and supports the main plots and tables.
- The important file types are:
  - `eval_data_VirtualMission_*.csv`
  - `Ki_sweep_results.json`

## Experiments

| Experiment | Script |
|---|---|
| Backbone ablation | `python scripts/offline/run_backbone_ablation.py` |
| t-SNE evolution | `python scripts/evaluation/plot_tsne_astar.py` |
| Mission comparison | `python scripts/evaluation/plot_comparison_mission.py` |
| Triplet vs MSE | `python scripts/evaluation/compare_online_triplet_vs_mse.py` |
| Ki sweep | `python scripts/evaluation/simulate_Ki_sweep.py` then `python scripts/evaluation/plot_Ki_sweep.py` |
| RMSE table | `python scripts/evaluation/export_rmse_table.py` |

## Recommended Order

1. `bash setup_system.sh`
2. `bash setup_env.sh`
3. `bash install_px4.sh`
4. `bash scripts/extract_logs.sh`
5. `python scripts/missions/mission_collect.py`
6. `python scripts/alignment/generate_dtw_triplets.py`
7. `python scripts/offline/train_offline_lightning.py`
8. `bash scripts/run_evaluations_mission.sh`
9. `python scripts/evaluation/plot_comparison_mission.py`

## Notes

- `install_px4.sh` pins PX4 to the exact experiment commit.
- `NF_MODEL_PATH` points to `checkpoints/neural_fly_daiml_best.pth`.
- The repository does not use Git LFS.
- If you relocate the repository, no code change is needed because all internal paths are rooted at `config.py`.
