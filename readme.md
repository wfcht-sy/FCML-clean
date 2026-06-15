# FCML: Offline Training & Online Adaptive Control Framework

FCML is a flight-control research codebase for offline model training, online adaptive flight evaluation, and visualization under wind disturbances.

## Requirements
- Ubuntu 20.04 / 22.04
- Python 3.9
- PX4-Autopilot 1.13+ and Gazebo 11

## Quick Setup
```bash
bash setup_system.sh
bash setup_env.sh
bash install_px4.sh
```

## Data Preparation
Raw flight logs are stored in `raw_logs/` as `.ulg` files. Rebuild derived datasets with:
```bash
bash scripts/extract_logs.sh
python scripts/missions/mission_collect.py
python scripts/alignment/generate_dtw_triplets.py
```

## Common Workflows
```bash
python scripts/offline/run_backbone_ablation.py
python scripts/evaluation/plot_tsne_astar.py
python scripts/evaluation/plot_comparison_mission.py
python scripts/evaluation/plot_backbone_ablation.py
python scripts/evaluation/export_rmse_table.py
```

## Repository Layout
- `baseline_test/`: baseline flight evaluation
- `checkpoints/`: model checkpoints
- `docs/`: design and theory notes
- `figures/`: generated figures
- `raw_logs/`: source `.ulg` logs
- `scripts/`: training, evaluation, and mission scripts
- `training_results/`: training curves and run artifacts
- `tsne_checkpoints/`: t-SNE training artifacts

## Notes
- This repository does not use Git LFS.
- Derived CSVs should be regenerated locally when needed.
