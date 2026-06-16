# FCML: Offline Training & Online Adaptive Control Framework

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_20.04%20%7C%2022.04-orange)
![PX4](https://img.shields.io/badge/PX4-main%402fd4150-green)

FCML is a flight-control research codebase for learning disturbance-aware control policies, comparing them against classical baselines, and visualizing performance under simulated wind disturbances.

This public clean repository is organized around one reproducible pipeline:

```mermaid
flowchart LR
  A["Raw PX4 `.ulg` logs"] --> B["Log extraction"]
  B --> C["Processed flight CSVs"]
  C --> D["DTW triplets / training samples"]
  D --> E["Offline FCML training"]
  E --> F["Online PX4/Gazebo evaluation"]
  F --> G["Figures and tables"]
```

## Dependencies and Prerequisites

**System Requirements & Tools:**
- **OS**: Ubuntu 20.04 / 22.04 LTS
- **Python**: Python 3.9
- **Flight Controller Simulation**: PX4-Autopilot `main@2fd4150b389b0bac3812d577be0db70b3360587f` (`v1.15.0-beta1-623-g2fd4150b38`) and Gazebo 11
- **Git**: standard Git is sufficient; this clean repo does **not** use Git LFS

**Note:** The provided installation scripts are intended to be run on clean Ubuntu LTS installations to prevent conflicts.

**Reference PX4 revision used in the experiments:**

```bash
git describe --always --tags
# v1.15.0-beta1-623-g2fd4150b38

git log -1 --oneline
# 2fd4150b38 differential: Add stabilized and position mode (#23669)
```

## Automated Setup Scripts

Instead of a monolithic installation, this repository provides transparent and separate setup shell scripts.

First, retrieve the repository:

```bash
git clone https://github.com/wfcht-sy/FCML-clean.git
cd FCML-clean
```

**Step 1: Install System Dependencies**

```bash
bash setup_system.sh
```

**Step 2: Python / Conda Environment**

```bash
bash setup_env.sh
conda activate fcml
```

**Step 3: Setup PX4 Simulator**

```bash
bash install_px4.sh
```

The installer checks out the exact PX4 commit used in the FCML experiments:

```bash
cd ~/PX4-Autopilot
git describe --always --tags
git rev-parse HEAD
```

Expected values:

- `git describe --always --tags`: `v1.15.0-beta1-623-g2fd4150b38`
- `git rev-parse HEAD`: `2fd4150b389b0bac3812d577be0db70b3360587f`

## Manual Dependency Installation

Due to hardware variability, you must manually install PyTorch suited to your machine.

**For CPU-only machines:**

```bash
conda activate fcml
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**For GPU (NVIDIA CUDA) setups:**

```bash
conda activate fcml
pip install torch torchvision torchaudio
```

After installing `torch`, install the logging and training modules:

```bash
pip install pytorch-lightning==2.6.0 tensorboard tensorboardX
```

## Quick Start

1. Set up the system dependencies, Python environment, and PX4/Gazebo.
2. Extract the raw `.ulg` logs into processed CSV data.
3. Generate DTW triplets for FCML training.
4. Train FCML and the ablation variants.
5. Run the online mission evaluations.
6. Generate plots and summary tables.

## Data Extraction from Raw Logs

To keep the repository lightweight, only the compressed `.ulg` raw flight logs are stored. To reproduce plots, extract CSV metrics from these logs:

```bash
bash scripts/extract_logs.sh
python scripts/missions/mission_collect.py
python scripts/alignment/generate_dtw_triplets.py
```

## Directory Structure

```text
FCML-clean
├── config.py
├── environment.yml
├── install_px4.sh
├── readme.md
├── setup_env.sh
├── setup_system.sh
│
├── baseline_test/
├── checkpoints/
├── docs/
├── figures/
├── raw_logs/
├── scripts/
│   ├── alignment/
│   ├── evaluation/
│   ├── missions/
│   ├── offline/
│   └── tests/
├── training_results/
└── tsne_checkpoints/
```

### Key Folders

- `raw_logs/`: source `.ulg` flight logs used to rebuild datasets.
- `scripts/`: data extraction, offline training, mission control, and plotting scripts.
- `checkpoints/`: curated model weights used by online controllers.
- `figures/`: generated figures for analysis and presentation.
- `training_results/`: training logs, curves, and intermediate artifacts.
- `tsne_checkpoints/`: snapshots used for t-SNE analysis.
- `baseline_test/`: baseline-only testing and comparison assets.
- `docs/`: project notes and supporting documentation.
- `processed_data/`: generated locally from `raw_logs/`.
- `dtw_triplets_data/`: generated locally for metric learning.
- `eval_results/`: evaluation outputs and extracted metrics.
- `table_results/`: CSV summaries for tables.
- `tsne_results/`: intermediate representation dumps for manifold analysis.

## Naming Conventions

| Code Name | Description |
|---|---|
| `FCML` | Proposed method with DTW-triplet alignment |
| `NoTriplet` | FCML backbone trained without triplet loss |
| `Neural-Fly` | Neural-Fly / DAIML baseline |
| `Baseline` | Standard PID controller |
| `INDI` | Incremental Nonlinear Dynamic Inversion |
| `L1` | L1 adaptive control |

## Quick Start (Evaluations & Training)

Before running evaluations, make sure your PX4 checkout matches the reference revision above.

1. **Backbone Ablation & Training Curves**

   ```bash
   conda activate fcml
   python scripts/offline/run_backbone_ablation.py
   python scripts/evaluation/plot_backbone_ablation.py
   ```

2. **Generate t-SNE Evolution**

   ```bash
   conda activate fcml
   python scripts/evaluation/plot_tsne_astar.py
   ```

3. **Online Flight Evaluation**

   ```bash
   conda activate fcml
   python scripts/evaluation/plot_comparison_mission.py
   ```

4. **Online Ablation: Triplet vs MSE**

   ```bash
   conda activate fcml
   python scripts/evaluation/compare_online_triplet_vs_mse.py
   ```

5. **Ki Parameter Sweep**

   ```bash
   conda activate fcml
   python scripts/evaluation/simulate_Ki_sweep.py
   python scripts/evaluation/plot_Ki_sweep.py
   ```

6. **Tracking Error Table Extraction**

   ```bash
   conda activate fcml
   python scripts/evaluation/export_rmse_table.py
   ```

## Offline Training

Train the main FCML model with:

```bash
python scripts/offline/train_offline_lightning.py
```

Useful offline variants:

```bash
python scripts/offline/run_backbone_ablation.py
python scripts/offline/run_ablations.py
python scripts/offline/train_offline_tsne.py
python scripts/offline/train_original_nf_daiml.py
```

These scripts correspond to the offline experiments in the repository:

- `train_offline_lightning.py`: main FCML training.
- `run_backbone_ablation.py`: backbone and loss ablation.
- `run_ablations.py`: broader offline ablation suite.
- `train_offline_tsne.py`: feature visualization checkpoints for t-SNE analysis.
- `train_original_nf_daiml.py`: Neural-Fly / DAIML reference training path.

## Online Evaluation

The mission scripts are used for PX4/Gazebo-based evaluation:

```bash
bash scripts/run_quick_test.sh
bash scripts/run_notriplet_eval.sh
bash scripts/run_evaluations_mission.sh
```

Common mission-level helpers:

- `scripts/missions/online_mission_fast_verify.py`
- `scripts/missions/online_mission_compare.py`
- `scripts/missions/mission_fly_single.py`
- `scripts/missions/mission_fly_random.py`
- `scripts/missions/mission_collect.py`
- `scripts/set_wind.sh`

All online evaluation scripts assume `PX4_DIR` points to a PX4 checkout compatible with:

- commit: `2fd4150b389b0bac3812d577be0db70b3360587f`
- describe: `v1.15.0-beta1-623-g2fd4150b38`

## Experiment Guide

The main public experiments are organized as follows:

1. **Backbone ablation**  
   Compare FCML with the NoTriplet variant and related baselines.

2. **t-SNE visualization**  
   Track feature separation across training stages and compare triplet vs non-triplet training.

3. **Mission-level evaluation**  
   Compare tracking trajectories and disturbance estimates under different wind conditions.

4. **Triplet vs MSE online comparison**  
   Measure the effect of triplet learning on online performance.

5. **Ki sweep**  
   Inspect the effect of integral gain settings on tracking performance.

6. **Table extraction**  
   Export RMSE and tracking-error statistics for reporting.

## Analysis and Figures

Generate the main analysis outputs with:

```bash
python scripts/evaluation/plot_backbone_ablation.py
python scripts/evaluation/plot_tsne_astar.py
python scripts/evaluation/plot_comparison_mission.py
python scripts/evaluation/compare_online_triplet_vs_mse.py
python scripts/evaluation/simulate_Ki_sweep.py
python scripts/evaluation/plot_Ki_sweep.py
python scripts/evaluation/export_rmse_table.py
python scripts/evaluation/plot_training_curve.py
python scripts/evaluation/plot_fast_verify.py
```

Representative outputs include:

- `fig_backbone_ablation.png`
- `tsne_evolution_final_v2.png`
- `fig2_tracking_trajectory_grid.png`
- `fig3_disturbance_grid_x.png`
- `fig3_disturbance_grid_y.png`
- `fig3_disturbance_grid_z.png`
- `fig_triplet_vs_mse_online.png`
- `tracking_error_statistics.csv`

## Code Refactoring & Compliance

1. Controllers are organized so baseline and learning-based methods can be compared under the same mission interface.
2. `virtual_navigator.py` and `kinematic_smoother.py` are separated into reusable mission modules.
3. `FCML-clean` removes Git LFS assumptions; large derived CSVs should be regenerated locally instead of being tracked in history.
4. Raw `.ulg` logs are retained as the source of truth for dataset reconstruction.

## Recommended Reproduction Order

1. Install the system dependencies, Python environment, and PX4/Gazebo.
2. Extract the raw `.ulg` logs into processed CSV data.
3. Generate DTW triplets for FCML training.
4. Train FCML and the ablation variants.
5. Run the online mission evaluations.
6. Generate figures and summary tables.

## Notes

- This repository does not use Git LFS.
- Large derived CSVs and logs should be recreated locally when needed.
- `PX4_DIR` can be overridden if PX4 is installed outside the default path.
- `install_px4.sh` installs the exact PX4 revision used in the current FCML experiments rather than tracking the latest upstream stable release.
- Public readers should treat `checkpoints/` and `raw_logs/` as the authoritative inputs for reproducing the experiments.
