# FCML

Clean private mirror of the FCML project for collaboration.

## What is included
- Source code and scripts
- Raw flight logs in `raw_logs/` (`.ulg` only, no LFS)
- Tracked model checkpoints and final figures

## What is omitted
- Derived CSV outputs such as `processed_data/`, `dtw_triplets_data/`, `eval_results/`, `table_results/`, and `tsne_results/`
- Re-generated cache and log files

## Rebuild data
```bash
bash scripts/extract_logs.sh
python scripts/missions/mission_collect.py
python scripts/alignment/generate_dtw_triplets.py
```

## Setup
Follow `environment.yml`, then run the setup scripts as needed:
```bash
bash setup_system.sh
bash setup_env.sh
bash install_px4.sh
```

## Notes
- This repo does not use Git LFS.
- `raw_logs/` stores direct Git-tracked source logs.
- Generated CSVs should stay out of version control.
