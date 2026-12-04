# FCML: Feature-Constrained Meta-Learning for Adaptive Quadrotor Control

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_20.04-orange)
![PX4](https://img.shields.io/badge/PX4-v1.15.4-green)

FCML learns nonlinear disturbance basis functions from flight data and adapts their coefficients online to compensate for aerodynamic disturbances during quadrotor flight.

This repository contains the datasets, trained models, and scripts for reproducing the figures and conducting the experiments in our paper.

Here is the file structure:

```
FCML/
├── data/
│   ├── raw_ulgs/               Raw flight logs from SITL simulations
│   ├── processed/              Processed flight data (generated locally)
│   └── dtw_triplets/           DTW-aligned training samples (generated locally)
├── models/
│   └── fcml/                   FCML, NoTriplet, and Neural-Fly model weights
├── results/
│   ├── evaluation/
│   │   ├── normal/             Flight data under different wind conditions
│   │   ├── normal_old/         Flight data for trajectory and disturbance plots
│   │   ├── wara/               Flight data under gyroscope attacks
│   │   └── Ki_sweep_results.json
│   └── experiments/
│       ├── ablation/           Training configurations and validation results
│       └── tsne_training/      t-SNE visualization data
├── figures/                    Output figures (generated locally)
├── scripts/
│   ├── alignment/              DTW triplet generation
│   ├── evaluation/             Data analysis and figure generation
│   ├── missions/               Flight control and data collection
│   ├── offline/                Model definitions and training
│   ├── wara/                   Flight experiments under gyroscope attacks
│   └── run_paper_figures.sh     Generate all paper figures
├── docs/
│   └── px4_wind_reference/     Gazebo wind plugin source code and patch
├── PX4-Autopilot/              PX4 firmware (installed locally)
├── config.py                   Path configuration
├── environment.yml             Conda environment specification
├── setup_system.sh             System package installer
├── setup_env.sh                Conda environment installer
├── install_px4.sh              PX4-Autopilot installer
└── README.md
```

## Setup

The simulation environment uses **Ubuntu 20.04 LTS**, **Python 3.10**, **PX4 v1.15.4**, and **Gazebo Classic 11**.

### For Quick Results (plot & data extraction)

Install the system packages and create the `fcml` Conda environment from the repository root:

```bash
bash setup_system.sh
bash setup_env.sh
conda activate fcml
```

If Miniconda has just been installed, initialize Conda in the current shell before activating the environment:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate fcml
```

The environment provides the Python dependencies for data processing and figure generation.

### For Full Pipeline (training + simulation)

1. **Install PyTorch** matching your hardware. See [pytorch.org](https://pytorch.org/get-started/previous-versions/) for other CUDA versions.

   ```bash
   # CPU-only
   pip install torch --index-url https://download.pytorch.org/whl/cpu

   # GPU (CUDA 11.8)
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   ```

   Install the additional dependencies for model training:

   ```bash
   pip install pytorch-lightning tensorboard
   ```

2. **Install PX4-Autopilot**.

   ```bash
   bash install_px4.sh
   ```

   This script downloads PX4 v1.15.4 and installs its dependencies. Reboot the system after installation.

3. **Install the Gazebo wind plugin and build PX4 SITL**.

   Open a shell in the repository root and activate the Conda environment.

   ```bash
   conda activate fcml
   export PX4_DIR="$PWD/PX4-Autopilot"

   bash scripts/apply_gazebo_dynwind_patch.sh

   cd "$PX4_DIR"
   make px4_sitl_default gazebo_iris__windy
   ```

   The simulator starts with the dynamic wind plugin enabled.

## Path Configuration

`config.py` defines the paths to datasets, model weights, evaluation results, and figures relative to the repository root.

By default, PX4-Autopilot is installed in the `PX4-Autopilot/` directory. Set `PX4_DIR` before running flight experiments:

```bash
export PX4_DIR="$PWD/PX4-Autopilot"
```

If PX4 is installed elsewhere, replace the path with your installation directory.

## Artifact Evaluation Guide

### Reproduce Paper Figures from Committed Data

All paper figures can be generated directly from the committed experimental data. This section requires only the Conda environment described in **Setup**.

- **Preparation**: Open a shell in the repository root folder and activate the Conda environment.
- **Execution**: Run the following command to generate all paper figures:

  ```bash
  bash scripts/run_paper_figures.sh
  ```

  Alternatively, run the following scripts to generate individual figures:

  ```bash
  # Cross-track RMSE under different wind conditions
  python3 scripts/evaluation/plot_cross_track_rmse_by_controller.py

  # Trajectory tracking performance
  python3 scripts/evaluation/plot_trajectory_tracking_error_grid.py

  # Disturbance estimation along the X, Y, and Z axes
  python3 scripts/evaluation/plot_disturbance_estimation_grid.py

  # Integral gain (Ki) selection
  python3 scripts/evaluation/plot_ki_sweep_cross_track_rmse.py

  # Online tracking performance with and without triplet loss
  python3 scripts/evaluation/plot_online_tracking_triplet_vs_no_triplet.py

  # Feature evolution during training (t-SNE)
  python3 scripts/evaluation/plot_tsne_training_evolution.py

  # Validation MSE across six-fold cross-validation
  python3 scripts/evaluation/plot_validation_mse_mechanism_comparison.py

  # Tracking performance under normal and attack conditions
  bash scripts/evaluation/plot_cross_track_rmse_normal_vs_attack_pid_fcml.sh
  ```

- **Result**: Ten PDF figures are generated in `figures/`.

### Process Flight Logs and Generate Training Data

This section converts the raw flight logs into processed training and test datasets and generates DTW alignments for FCML training. The repository provides flight logs collected under six training and five test wind conditions.

- **Preparation**: Open a shell in the repository root folder and activate the Conda environment.

- **Execution**:

  To collect new flight data, complete the PX4 setup and set `PX4_DIR` as described above. Run:

  ```bash
  pip install pyulog
  bash scripts/auto_collect_split.sh
  ```

  The script automatically launches SITL simulations under different wind conditions, using random spline trajectories for training data and figure-eight trajectories for test data. The collected flight logs replace the existing logs in `data/raw_ulgs/`.

  To process the flight logs and generate training data, run:

  ```bash
  # Convert .ulg files to per-topic CSV files
  bash scripts/extract_logs.sh

  # Generate processed flight data at 50 Hz
  python3 scripts/missions/mission_collect.py

  # Generate DTW alignments across training wind conditions
  python3 scripts/alignment/generate_dtw_triplets.py
  ```

- **Result**:
  - `data/raw_ulgs/`: Raw flight logs and extracted topic CSVs.
  - `data/processed/`: Processed flight data containing velocity, attitude, actuator outputs, and estimated aerodynamic disturbances.
  - `data/dtw_triplets/dtw_alignment_manifest.npz`: DTW alignment manifest for triplet training.
  - `data/dtw_triplets/pairs/`: Pairwise DTW alignments between training wind conditions.

### Train FCML and Baseline Controllers

Trains the FCML and Neural-Fly models and conducts the ablation experiments.

- **Preparation**: Complete the data processing steps above. `data/dtw_triplets/dtw_alignment_manifest.npz` must exist.
- **Execution**:
  ```bash
  # Train FCML with DTW-triplet metric learning
  python3 scripts/offline/train_offline_lightning.py

  # Train Neural-Fly / DAIML baseline
  python3 scripts/offline/train_original_nf_daiml.py

  # Train models for the loss function ablation
  python3 scripts/offline/run_backbone_ablation.py
  ```

  To reproduce the validation MSE comparison, conduct six-fold cross-validation with 300 epochs per fold:

  ```bash
  # FCML and Neural-Fly
  python3 scripts/offline/run_regularization_ablation.py \
      --model both --validation_protocol kfold \
      --schemes baseline_none --no_early_stopping \
      --manifest data/dtw_triplets/dtw_alignment_manifest.npz \
      --output_root results/experiments/ablation_reproduced \
      --experiment_group kfold_20260903_baseline_full300

  # NoTriplet
  python3 scripts/offline/run_regularization_ablation.py \
      --model no_triplet --validation_protocol kfold \
      --schemes baseline_none --no_early_stopping \
      --manifest data/dtw_triplets/dtw_alignment_manifest.npz \
      --output_root results/experiments/ablation_reproduced \
      --experiment_group kfold_20260903_no_triplet_full300
  ```

  Generate the validation MSE figure from the new training results:

  ```bash
  python3 scripts/evaluation/plot_validation_mse_mechanism_comparison.py \
      --input_dir results/experiments/ablation_reproduced
  ```

- **Result**: FCML and Neural-Fly model weights are saved to `models/fcml/`. The loss function ablation results are saved to `results/training/backbone_ablation/`, and the cross-validation results are saved to `results/experiments/ablation_reproduced/`.

### Evaluate Controllers in Simulated Flight

Evaluates FCML, PID, INDI, L1, and Neural-Fly under five wind conditions, with NoTriplet as an ablation of FCML.

- **Preparation**: Ensure PX4-Autopilot is installed and compiled, and the model weights are available in `models/fcml/`.
- **Execution**:
  ```bash
  # Controller comparison and triplet ablation under five wind conditions
  bash scripts/run_evaluations_mission.sh --force-rerun

  # NoTriplet ablation
  bash scripts/run_notriplet_eval.sh
  ```

  To evaluate PID and FCML under gyroscope attacks, set `PX4_DIR` to the WARA-PX4 installation directory and run:

  ```bash
  bash scripts/wara/run_wara_fcml.sh FCML,Baseline
  ```

- **Result**: New evaluation records are saved to `results/evaluation/normal/` and `results/evaluation/wara/`.

## Naming Conventions

| Name | Description |
|---|---|
| **FCML** | Proposed method — PhiNet backbone with DTW-triplet metric learning |
| **NoTriplet** | Ablation — same PhiNet backbone, trained with MSE-only loss (no triplet) |
| **Neural-Fly / DAIML** | Published baseline from prior work |
| **Baseline** | Standard PID controller built into PX4 |
| **INDI** | Incremental Nonlinear Dynamic Inversion controller |
| **L1** | L1 adaptive control law |
