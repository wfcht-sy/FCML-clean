#!/usr/bin/env python3
"""Run regularization screening and leave-one-wind-out ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


PROJECT_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "config.py").is_file()
    and (parent / "scripts" / "offline").is_dir()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.offline.run_fcml_triplet_experiment import run as run_fcml
from scripts.offline.train_no_triplet_lightning import run as run_no_triplet
from scripts.offline.train_neural_fly_lightning import run as run_neural_fly


SCHEMES = {
    "baseline_none": (0.0, 0.0),
    "spectral_norm_only": (2.0, 0.0),
    "a_star_norm_only": (0.0, 10.0),
    "spectral_and_a_star": (2.0, 10.0),
}


def _configure_logger(log_path):
    logger = logging.getLogger("fcml_regularization_ablation")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def _training_conditions(processed_dir):
    paths = sorted(Path(processed_dir).glob("processed_train_*wind.csv"))
    return [path.stem[len("processed_train_"):] for path in paths]


def _manifest_conditions(manifest_path):
    with np.load(manifest_path, allow_pickle=False) as manifest:
        return sorted(
            set(manifest["anchor_conditions"].astype(str).tolist())
            | set(manifest["positive_conditions"].astype(str).tolist())
        )


def _audit_training_inputs(args, model_names, logger):
    conditions = _training_conditions(args.processed_dir)
    if len(conditions) != 6:
        raise ValueError(
            f"Expected six processed training wind groups, found {conditions}"
        )
    logger.info("Observed six training wind groups: %s", conditions)

    if "fcml" in model_names or "no_triplet" in model_names:
        manifest_conditions = _manifest_conditions(args.manifest)
        if manifest_conditions != conditions:
            raise ValueError(
                "DTW manifest wind groups do not match processed training groups: "
                f"{manifest_conditions} != {conditions}"
            )
        logger.info(
            "Observed DTW manifest contains only the six training groups: %s",
            manifest_conditions,
        )
    logger.info("Action: processed_test is excluded from screening and K-fold runs")
    return conditions


def _best_validation_metric(experiment_dir):
    metrics_path = Path(experiment_dir) / "logs/version_0/metrics.csv"
    metrics = pd.read_csv(metrics_path)
    validation_metrics = metrics.dropna(subset=["val_mse"])
    best = validation_metrics.loc[validation_metrics["val_mse"].idxmin()]
    return float(best["val_mse"]), int(best["epoch"]), len(validation_metrics)


def _progress_observation(experiment_dir):
    metrics_path = Path(experiment_dir) / "logs/version_0/metrics.csv"
    if not metrics_path.exists():
        return "initializing"
    metrics = pd.read_csv(metrics_path)
    latest_epoch = int(metrics["epoch"].max())
    validation_epochs = int(metrics["val_mse"].notna().sum())
    return f"epoch={latest_epoch} validation_epochs={validation_epochs}"


def _run_job(model_name, scheme_name, fold_condition, args, experiment_dir):
    model_args = argparse.Namespace(**vars(args))
    model_args.output_dir = Path(experiment_dir)
    model_args.fold_condition = fold_condition
    model_args.skip_test = True
    spectral_bound, a_star_limit = SCHEMES[scheme_name]
    model_args.spectral_norm_bound = spectral_bound
    model_args.a_star_norm_limit = a_star_limit

    if model_name == "fcml":
        run_fcml(model_args)
    elif model_name == "no_triplet":
        run_no_triplet(model_args)
    else:
        run_neural_fly(model_args)

    best_val_mse, best_epoch, validation_epochs = _best_validation_metric(
        experiment_dir
    )
    return {
        "model": model_name,
        "scheme": scheme_name,
        "fold_condition": fold_condition,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "validation_epochs": validation_epochs,
        "output_dir": str(experiment_dir),
    }


def _write_scheme_config(scheme_dir, model_name, scheme_name, protocol, folds, args):
    spectral_bound, a_star_limit = SCHEMES[scheme_name]
    (scheme_dir / "ablation_config.json").write_text(
        json.dumps(
            {
                "model": model_name,
                "scheme": scheme_name,
                "validation_protocol": protocol,
                "folds": folds,
                "spectral_norm_bound": spectral_bound,
                "a_star_norm_limit": a_star_limit,
                "test_data_used": False,
                "early_stop_patience": args.early_stop_patience,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _prepare_jobs(args, model_names, scheme_names, conditions):
    jobs = []
    model_group_roots = {}
    for model_name in model_names:
        model_group_root = Path(args.output_root) / model_name / args.experiment_group
        if model_group_root.exists():
            raise FileExistsError(
                f"Experiment group already exists: {model_group_root}"
            )
        model_group_root.mkdir(parents=True)
        model_group_roots[model_name] = model_group_root

    for scheme_name in scheme_names:
        for model_name in model_names:
            model_group_root = model_group_roots[model_name]
            scheme_dir = model_group_root / scheme_name
            scheme_dir.mkdir()
            folds = ["fixed_train_val"] if args.validation_protocol == "screening" else conditions
            _write_scheme_config(
                scheme_dir,
                model_name,
                scheme_name,
                args.validation_protocol,
                folds,
                args,
            )

            fold_conditions = [None] if args.validation_protocol == "screening" else conditions
            for fold_condition in fold_conditions:
                label = "screening" if fold_condition is None else f"fold_{fold_condition}"
                experiment_dir = scheme_dir / label
                if experiment_dir.exists():
                    raise FileExistsError(
                        f"Experiment directory already exists: {experiment_dir}"
                    )
                jobs.append(
                    (model_name, scheme_name, fold_condition, args, experiment_dir)
                )
    return jobs


def _run_jobs(jobs, args, logger):
    logger.info("Action: queue %d training jobs", len(jobs))
    started = time.monotonic()
    records = []
    if args.parallel_jobs == 1:
        for job in jobs:
            try:
                record = _run_job(*job)
            except Exception:
                logger.exception(
                    "Observation: failed %s/%s %s",
                    job[0],
                    job[1],
                    job[2] or "screening",
                )
                raise
            records.append(record)
            logger.info(
                "Observation: %s/%s %s best_val_mse=%.8f best_epoch=%d; "
                "test_skipped=true",
                record["model"],
                record["scheme"],
                record["fold_condition"] or "screening",
                record["best_val_mse"],
                record["best_epoch"],
            )
    else:
        with ProcessPoolExecutor(max_workers=args.parallel_jobs) as executor:
            futures = {executor.submit(_run_job, *job): job for job in jobs}
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=30)
                if not done:
                    progress = ", ".join(
                        f"{futures[future][0]}/{futures[future][1]}/"
                        f"{futures[future][2] or 'screening'}:"
                        f"{_progress_observation(futures[future][4])}"
                        for future in pending
                    )
                    logger.info("Observation: heartbeat; running=%s", progress)
                    continue
                for future in done:
                    job = futures[future]
                    try:
                        record = future.result()
                    except Exception:
                        logger.exception(
                            "Observation: failed %s/%s %s",
                            job[0],
                            job[1],
                            job[2] or "screening",
                        )
                        for pending_future in pending:
                            pending_future.cancel()
                        raise
                    records.append(record)
                    logger.info(
                        "Observation: %s/%s %s best_val_mse=%.8f best_epoch=%d; "
                        "test_skipped=true",
                        record["model"],
                        record["scheme"],
                        record["fold_condition"] or "screening",
                        record["best_val_mse"],
                        record["best_epoch"],
                    )

    elapsed = time.monotonic() - started
    logger.info("Observation: completed %d jobs in %.1f seconds", len(records), elapsed)
    return sorted(
        records,
        key=lambda record: (
            record["model"],
            record["scheme"],
            record["fold_condition"] or "screening",
        ),
    )


def run(args):
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    logger = _configure_logger(output_root / "ablation_execution.log")
    logger.info("Action: initialize regularization ablation")
    logger.info(
        "Observation: cpu_count=%s OMP_NUM_THREADS=%s MKL_NUM_THREADS=%s "
        "parallel_jobs=%d",
        os.cpu_count(),
        os.environ.get("OMP_NUM_THREADS", "unset"),
        os.environ.get("MKL_NUM_THREADS", "unset"),
        args.parallel_jobs,
    )
    logger.info(
        "Action: selection policy is minimum maximum normalized validation regret "
        "across FCML and Neural-Fly"
    )

    scheme_names = args.schemes or list(SCHEMES)
    model_names = {
        "both": ("fcml", "neural_fly"),
        "all": ("fcml", "neural_fly", "no_triplet"),
    }.get(args.model, (args.model,))
    conditions = _audit_training_inputs(args, model_names, logger)
    jobs = _prepare_jobs(args, model_names, scheme_names, conditions)
    records = _run_jobs(jobs, args, logger)

    summary_path = output_root / f"ablation_summary_{args.experiment_group}.json"
    if summary_path.exists():
        raise FileExistsError(f"Summary file already exists: {summary_path}")
    summary_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    logger.info("Observation: wrote summary %s", summary_path)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_root",
        type=Path,
        default=PROJECT_ROOT / "results/experiments/ablation",
    )
    parser.add_argument(
        "--experiment_group", default="screening_20260903"
    )
    parser.add_argument(
        "--validation_protocol",
        choices=("screening", "kfold"),
        default="screening",
    )
    parser.add_argument(
        "--model",
        choices=("fcml", "neural_fly", "no_triplet", "both", "all"),
        default="all",
    )
    parser.add_argument("--schemes", nargs="+", choices=tuple(SCHEMES))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT
        / "results/experiments/tsne_triplet_compiled_20260902/manifest/"
        "dtw_alignment_manifest.npz",
    )
    parser.add_argument(
        "--processed_dir", type=Path, default=PROJECT_ROOT / "data/processed"
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--val_seed", type=int, default=20260903)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--adapt_size", type=int, default=256)
    parser.add_argument("--train_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_triplet", type=float, default=1.0)
    parser.add_argument("--triplet_schedule", default="floor")
    parser.add_argument("--triplet_decay_rate", type=float, default=0.99)
    parser.add_argument("--triplet_floor", type=float, default=0.1)
    parser.add_argument("--lambda_adv", type=float, default=0.1)
    parser.add_argument("--reg_lambda", type=float, default=1e-4)
    parser.add_argument("--limit_train_batches", type=int, default=None)
    parser.add_argument("--limit_val_batches", type=int, default=None)
    parser.add_argument("--limit_test_batches", type=int, default=None)
    parser.add_argument("--parallel_jobs", type=int, default=1)
    parser.add_argument("--early_stop_patience", type=int, default=50)
    parser.add_argument("--no_early_stopping", action="store_true")
    parser.add_argument("--spectral_norm_bound", type=float, default=0.0)
    parser.add_argument("--a_star_norm_limit", type=float, default=0.0)
    parsed_args = parser.parse_args()
    if parsed_args.no_early_stopping:
        parsed_args.early_stop_patience = None
    run(parsed_args)
