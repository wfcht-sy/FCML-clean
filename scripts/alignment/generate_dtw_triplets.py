#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build static cross-wind DTW alignments for lazy triplet training.

Every unordered pair of distinct wind conditions is aligned.  The default
output is a compact manifest; completed pair shards are resumable checkpoints.
"""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from fastdtw import fastdtw
from scipy.signal import savgol_filter
from scipy.spatial.distance import euclidean


# ================= Core Hyperparameters (tuned for 50Hz data) =================
DOWNSAMPLE_STEP = 1   # No downsampling at 50Hz (~8000 frames per flight)
DTW_RADIUS = 50       # Search radius (50 frames = 1.0s phase tolerance)
NEG_MARGIN = 150      # Negative sample offset (150 frames = 3.0s temporal distance)
DEFAULT_N_JOBS = -1
PAIR_SHARD_FORMAT_VERSION = 1
MANIFEST_FORMAT_VERSION = 2
NEGATIVE_SCOPE = "same_flight"
# ===============================================================================


def smooth_and_normalize_3d(v_3d, window=11, poly=3):
    """Smooth and normalize a 3D velocity sequence for DTW alignment."""
    v_smooth = np.zeros_like(v_3d)
    for i in range(3):
        w = min(window, len(v_3d) if len(v_3d) % 2 != 0 else len(v_3d) - 1)
        if w > 3:
            v_smooth[:, i] = savgol_filter(v_3d[:, i], window_length=w, polyorder=poly)
        else:
            v_smooth[:, i] = v_3d[:, i]
    return (v_smooth - np.mean(v_smooth, axis=0)) / (np.std(v_smooth, axis=0) + 1e-8)


def evaluate_alignment(v_a, v_p):
    """Compute alignment quality metrics (Pearson correlation and MSE)."""
    corr = np.corrcoef(v_a, v_p)[0, 1]
    mse = np.mean((v_a - v_p) ** 2)
    return corr, mse


def condition_name(path):
    """Extract ``nowind``/``10wind`` from a processed CSV path."""
    prefix = "processed_train_"
    name = Path(path).stem
    if not name.startswith(prefix):
        raise ValueError(f"Unexpected processed training filename: {path}")
    return name[len(prefix):]


def _pair_shard_name(csv_a, csv_p):
    """Return the deterministic filename for one unordered condition pair."""
    return f"{condition_name(csv_a)}__{condition_name(csv_p)}.npz"


def align_conditions(csv_a, csv_p, dtw_radius=DTW_RADIUS):
    """Return the static DTW path as real row indices for two conditions."""
    name_a = condition_name(csv_a)
    name_p = condition_name(csv_p)
    print(f"\nAligning pair: {name_a} -> {name_p}")

    df_a = pd.read_csv(csv_a)
    df_p = pd.read_csv(csv_p)
    v_a = df_a[["v_x", "v_y", "v_z"]].values
    v_p = df_p[["v_x", "v_y", "v_z"]].values
    guide_a = smooth_and_normalize_3d(v_a)[::DOWNSAMPLE_STEP]
    guide_p = smooth_and_normalize_3d(v_p)[::DOWNSAMPLE_STEP]

    print(
        f"   [Compute] Running FastDTW ({len(guide_a)} x {len(guide_p)} frames, "
        f"radius={dtw_radius})..."
    )
    start_time = time.time()
    distance, path_sub = fastdtw(guide_a, guide_p, radius=dtw_radius, dist=euclidean)
    print(f"   [Done] Elapsed: {time.time() - start_time:.2f}s | Warping distance: {distance:.2f}")

    path_sub = np.asarray(path_sub, dtype=np.int64)
    if path_sub.ndim != 2 or path_sub.shape[1] != 2:
        raise ValueError(f"FastDTW returned an invalid path for {name_a} -> {name_p}")
    valid = (
        (path_sub[:, 0] >= 0)
        & (path_sub[:, 1] >= 0)
        & (path_sub[:, 0] < len(guide_a))
        & (path_sub[:, 1] < len(guide_p))
    )
    path_sub = path_sub[valid]
    anchor_indices = path_sub[:, 0] * DOWNSAMPLE_STEP
    positive_indices = path_sub[:, 1] * DOWNSAMPLE_STEP

    aligned_v_a = v_a[anchor_indices, 0]
    aligned_v_p = v_p[positive_indices, 0]
    norm_v_a = (aligned_v_a - np.mean(aligned_v_a)) / (np.std(aligned_v_a) + 1e-8)
    norm_v_p = (aligned_v_p - np.mean(aligned_v_p)) / (np.std(aligned_v_p) + 1e-8)
    corr, mse = evaluate_alignment(norm_v_a, norm_v_p)
    print(f"   [Validation] Pearson r: {corr:.4f} | Warped MSE: {mse:.4f}")
    if corr >= 0.95:
        print("      [PASS] Peaks and valleys precisely aligned.")
    elif corr >= 0.85:
        print("      [WARN] Acceptable alignment quality; minor distortion from wind effects.")
    else:
        print("      [FAIL] Severe misalignment detected!")

    return csv_a, csv_p, anchor_indices, positive_indices


def _write_npz_atomic(path, **arrays):
    """Write one small NumPy artifact without leaving a partial final file."""
    path = Path(path)
    temporary_path = path.with_name(f".{path.name}.tmp.npz")
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_pair_shard(shard_path, csv_a, csv_p, alignment, dtw_radius):
    """Persist only one pair's alignment indices and input metadata."""
    anchor_indices, positive_indices = alignment
    _write_npz_atomic(
        shard_path,
        format_version=np.asarray(PAIR_SHARD_FORMAT_VERSION, dtype=np.int64),
        anchor_condition=np.asarray(condition_name(csv_a)),
        positive_condition=np.asarray(condition_name(csv_p)),
        source_a=np.asarray(Path(csv_a).name),
        source_p=np.asarray(Path(csv_p).name),
        dtw_radius=np.asarray(dtw_radius, dtype=np.int64),
        downsample_step=np.asarray(DOWNSAMPLE_STEP, dtype=np.int64),
        anchor_indices=np.asarray(anchor_indices, dtype=np.int64),
        positive_indices=np.asarray(positive_indices, dtype=np.int64),
    )


def _load_pair_shard(shard_path, csv_a, csv_p, dtw_radius):
    """Load and validate one completed pair checkpoint."""
    with np.load(shard_path, allow_pickle=False) as shard:
        metadata = (
            int(shard["format_version"]),
            str(shard["anchor_condition"]),
            str(shard["positive_condition"]),
            str(shard["source_a"]),
            str(shard["source_p"]),
            int(shard["dtw_radius"]),
            int(shard["downsample_step"]),
        )
        expected = (
            PAIR_SHARD_FORMAT_VERSION,
            condition_name(csv_a),
            condition_name(csv_p),
            Path(csv_a).name,
            Path(csv_p).name,
            int(dtw_radius),
            DOWNSAMPLE_STEP,
        )
        if metadata != expected:
            raise ValueError(f"pair shard metadata does not match: {shard_path}")
        return (
            np.array(shard["anchor_indices"], dtype=np.int64, copy=True),
            np.array(shard["positive_indices"], dtype=np.int64, copy=True),
        )


def _write_checkpoint(output_dir, completed, dtw_radius, negative_margin):
    """Record the completed pair shards after each successful write."""
    checkpoint_path = Path(output_dir) / "manifest.checkpoint.json"
    temporary_path = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
    payload = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "dtw_radius": int(dtw_radius),
        "downsample_step": DOWNSAMPLE_STEP,
        "negative_margin": int(negative_margin),
        "completed_pair_shards": sorted(completed),
    }
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, checkpoint_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _compute_pairs(condition_files, output_dir, dtw_radius, negative_margin, n_jobs):
    """Compute, validate, and persist unordered pair shards incrementally."""
    pair_dir = Path(output_dir) / "pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    alignments = {}
    pairs = list(combinations(condition_files, 2))
    completed = []
    pending = []

    for csv_a, csv_p in pairs:
        shard_name = _pair_shard_name(csv_a, csv_p)
        shard_path = pair_dir / shard_name
        if not shard_path.exists():
            pending.append((csv_a, csv_p))
            continue
        try:
            alignment = _load_pair_shard(shard_path, csv_a, csv_p, dtw_radius)
        except ValueError as error:
            print(f"Recomputing {shard_name}: {error}")
            pending.append((csv_a, csv_p))
            continue
        alignments[shard_name] = alignment
        completed.append(shard_name)
        print(f"Reusing pair alignment shard: {shard_name}")

    _write_checkpoint(output_dir, completed, dtw_radius, negative_margin)
    if not pending:
        return alignments

    jobs = (
        delayed(align_conditions)(csv_a, csv_p, dtw_radius)
        for csv_a, csv_p in pending
    )
    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        batch_size=1,
        return_as="generator_unordered",
    )(jobs)

    for csv_a, csv_p, anchor_indices, positive_indices in results:
        alignment = anchor_indices, positive_indices
        shard_path = pair_dir / _pair_shard_name(csv_a, csv_p)
        _write_pair_shard(shard_path, csv_a, csv_p, alignment, dtw_radius)
        alignments[shard_path.name] = alignment
        completed.append(shard_path.name)
        _write_checkpoint(output_dir, completed, dtw_radius, negative_margin)
        print(f"Saved pair alignment shard: {shard_path.name}")
    return alignments


def _manifest_arrays(condition_files, pair_alignments, negative_margin):
    """Assemble the compact manifest arrays in deterministic pair order."""
    pair_anchors = []
    pair_positives = []
    pair_shards = []
    pair_offsets = [0]
    all_anchor_indices = []
    all_positive_indices = []

    for csv_a, csv_p in combinations(condition_files, 2):
        shard_name = _pair_shard_name(csv_a, csv_p)
        indices_a, indices_p = pair_alignments[shard_name]
        pair_anchors.append(condition_name(csv_a))
        pair_positives.append(condition_name(csv_p))
        pair_shards.append(str(Path("pairs") / shard_name))
        all_anchor_indices.append(indices_a)
        all_positive_indices.append(indices_p)
        pair_offsets.append(pair_offsets[-1] + len(indices_a))

    return {
        "format_version": np.asarray(MANIFEST_FORMAT_VERSION, dtype=np.int64),
        "anchor_conditions": np.asarray(pair_anchors, dtype=str),
        "positive_conditions": np.asarray(pair_positives, dtype=str),
        "pair_shards": np.asarray(pair_shards, dtype=str),
        "offsets": np.asarray(pair_offsets, dtype=np.int64),
        "anchor_indices": np.concatenate(all_anchor_indices).astype(np.int64),
        "positive_indices": np.concatenate(all_positive_indices).astype(np.int64),
        "downsample_step": np.asarray(DOWNSAMPLE_STEP, dtype=np.int64),
        "negative_scope": np.asarray(NEGATIVE_SCOPE),
        "negative_time_unit": np.asarray("frames"),
        "negative_margin": np.asarray(negative_margin, dtype=np.int64),
    }


def build_manifest(input_dir, output_dir, dtw_radius=DTW_RADIUS,
                   negative_margin=NEG_MARGIN, n_jobs=DEFAULT_N_JOBS):
    """Build one static DTW path for every unordered training pair."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    condition_files = sorted(input_dir.glob("processed_train_*wind.csv"))
    if len(condition_files) < 2:
        raise FileNotFoundError(
            f"Need at least two processed wind CSVs in {input_dir}; "
            f"found {len(condition_files)}"
        )

    pair_alignments = _compute_pairs(
        condition_files, output_dir, dtw_radius, negative_margin, n_jobs
    )
    manifest_path = output_dir / "dtw_alignment_manifest.npz"
    _write_npz_atomic(
        manifest_path,
        **_manifest_arrays(condition_files, pair_alignments, negative_margin),
    )
    pair_count = len(condition_files) * (len(condition_files) - 1) // 2
    print(
        f"Saved DTW manifest: {manifest_path} "
        f"({pair_count} unordered pairs, {len(pair_alignments)} shards)"
    )
    return manifest_path


def main(args=None):
    import sys

    project_root = str(Path(__file__).resolve().parent.parent.parent)
    if project_root not in sys.path:
        sys.path.append(project_root)
    from config import DTW_DATA_DIR, PROCESSED_DIR

    parser = argparse.ArgumentParser(
        description="Build a compact DTW manifest for unordered training pairs."
    )
    parser.add_argument("--input_dir", type=Path, default=Path(PROCESSED_DIR))
    parser.add_argument("--output_dir", type=Path, default=Path(DTW_DATA_DIR))
    parser.add_argument("--dtw_radius", type=int, default=DTW_RADIUS)
    parser.add_argument("--negative_margin", type=int, default=NEG_MARGIN)
    parser.add_argument("--n_jobs", type=int, default=DEFAULT_N_JOBS)
    parsed_args = parser.parse_args(args)
    build_manifest(
        parsed_args.input_dir,
        parsed_args.output_dir,
        dtw_radius=parsed_args.dtw_radius,
        negative_margin=parsed_args.negative_margin,
        n_jobs=parsed_args.n_jobs,
    )


if __name__ == "__main__":
    main()
