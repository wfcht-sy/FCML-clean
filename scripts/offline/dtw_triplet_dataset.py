#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lazy Dataset for cross-wind DTW triplets.

The alignment manifest stores only static DTW index paths.  A and P are
looked up from the corresponding processed flight tensors, while N is
sampled at runtime from the anchor flight outside the temporal margin.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


FEATURE_COLUMNS = [
    "v_x", "v_y", "v_z", "q_w", "q_x", "q_y", "q_z",
    "pwm_1", "pwm_2", "pwm_3", "pwm_4",
]
FORCE_COLUMNS = ["f_x", "f_y", "f_z"]
FORCE_SCALE = 6.0


def processed_filename(condition):
    """Return the processed CSV filename for a condition stem."""
    return f"processed_train_{condition}.csv"


class DTWTripletDataset(Dataset):
    """Map a global manifest row to an A/P pair and a fresh temporal N.

    The returned tuple intentionally matches the former materialized CSV
    Dataset: ``state_a, force_a, state_p, force_p, state_n, force_n``.
    ``force_n`` is retained for compatibility even though the current loss
    uses only the negative state.
    """

    def __init__(
        self,
        manifest_path,
        processed_dir=None,
        negative_margin=None,
        split="all",
        val_fraction=0.2,
        fold_condition=None,
    ):
        if split not in {"all", "train", "val"}:
            raise ValueError("split must be 'all', 'train', or 'val'")
        if not 0.0 < float(val_fraction) < 1.0:
            raise ValueError("val_fraction must be between 0 and 1")

        self.manifest_path = Path(manifest_path)
        self.split = split
        self.val_fraction = float(val_fraction)
        self.fold_condition = fold_condition
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"DTW alignment manifest not found: {self.manifest_path}. "
                "Run scripts/alignment/generate_dtw_triplets.py first."
            )
        if self.manifest_path.suffix != ".npz":
            raise ValueError(
                "DTWTripletDataset now expects an .npz alignment manifest; "
                "regenerate the data instead of loading a materialized CSV."
            )

        with np.load(self.manifest_path, allow_pickle=False) as manifest:
            required = {
                "anchor_conditions", "positive_conditions", "offsets",
                "anchor_indices", "positive_indices", "downsample_step",
                "negative_margin",
            }
            missing = sorted(required.difference(manifest.files))
            if missing:
                raise ValueError(
                    f"Invalid DTW manifest {self.manifest_path}; missing: {missing}"
                )

            self.anchor_conditions = manifest["anchor_conditions"].astype(str)
            self.positive_conditions = manifest["positive_conditions"].astype(str)
            self.offsets = manifest["offsets"].astype(np.int64)
            self.anchor_indices = manifest["anchor_indices"].astype(np.int64)
            self.positive_indices = manifest["positive_indices"].astype(np.int64)
            self.downsample_step = int(manifest["downsample_step"])
            manifest_margin = int(manifest["negative_margin"])

        self.negative_margin = (
            manifest_margin if negative_margin is None else int(negative_margin)
        )
        self._validate_manifest()

        if processed_dir is None:
            processed_dir = self.manifest_path.parent.parent / "processed"
        self.processed_dir = Path(processed_dir)
        self.states = {}
        self.forces = {}
        for condition in sorted(
            set(self.anchor_conditions.tolist())
            | set(self.positive_conditions.tolist())
        ):
            self._load_condition(condition)

        self._condition_ranges = {
            condition: self._split_range(len(states))
            for condition, states in self.states.items()
        }
        self._manifest_rows = self._select_manifest_rows()
        if len(self) == 0:
            raise ValueError(
                f"DTW manifest contains no '{self.split}' samples: {self.manifest_path}"
            )

    def _validate_manifest(self):
        if self.downsample_step < 1:
            raise ValueError("Manifest downsample_step must be >= 1")
        if self.negative_margin < 0:
            raise ValueError("negative_margin must be >= 0")
        if len(self.anchor_conditions) != len(self.positive_conditions):
            raise ValueError("Manifest condition arrays have different lengths")
        if len(self.offsets) != len(self.anchor_conditions) + 1:
            raise ValueError("Manifest offsets length does not match pair count")
        if self.offsets[0] != 0 or np.any(np.diff(self.offsets) < 0):
            raise ValueError("Manifest offsets must be monotonically increasing from zero")
        if self.offsets[-1] != len(self.anchor_indices):
            raise ValueError("Manifest offsets do not cover anchor_indices")
        if len(self.anchor_indices) != len(self.positive_indices):
            raise ValueError("Manifest A/P index arrays have different lengths")
        if np.any(self.anchor_conditions == self.positive_conditions):
            raise ValueError("Manifest contains an anchor-positive pair from one condition")
        if len(self.anchor_conditions) == 0:
            raise ValueError("Manifest contains no wind-condition pairs")
        if self.fold_condition is not None and self.fold_condition not in set(
            self.anchor_conditions.tolist()
        ) | set(self.positive_conditions.tolist()):
            raise ValueError(
                f"Unknown fold condition '{self.fold_condition}' in manifest"
            )

    def _load_condition(self, condition):
        path = self.processed_dir / processed_filename(condition)
        if not path.exists():
            raise FileNotFoundError(
                f"Processed flight data for condition '{condition}' not found: {path}"
            )

        df = pd.read_csv(path)
        required = FEATURE_COLUMNS + FORCE_COLUMNS
        missing = sorted(set(required).difference(df.columns))
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

        states = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64, copy=True)
        for index in range(7, 11):
            if states[:, index].mean() > 100.0:
                states[:, index] = (states[:, index] - 1500.0) / 500.0
        forces = df[FORCE_COLUMNS].to_numpy(dtype=np.float64, copy=True) / FORCE_SCALE

        if not np.isfinite(states).all() or not np.isfinite(forces).all():
            raise ValueError(f"Non-finite values found in {path}")
        self.states[condition] = torch.from_numpy(states)
        self.forces[condition] = torch.from_numpy(forces)

    def _split_range(self, row_count):
        """Return the inclusive-exclusive row range for this Dataset split."""
        if self.split == "all" or self.fold_condition is not None:
            return 0, row_count
        cutoff = int(row_count * (1.0 - self.val_fraction))
        cutoff = min(max(cutoff, 1), max(0, row_count - 1))
        return (0, cutoff) if self.split == "train" else (cutoff, row_count)

    def _select_manifest_rows(self):
        """Keep A/P alignments whose two source rows share this split."""
        if self.split == "all":
            return np.arange(len(self.anchor_indices), dtype=np.int64)

        if self.fold_condition is not None:
            selected_rows = []
            for pair_index, (condition_a, condition_p) in enumerate(
                zip(self.anchor_conditions, self.positive_conditions)
            ):
                pair_has_fold = (
                    condition_a == self.fold_condition
                    or condition_p == self.fold_condition
                )
                if (self.split == "val") != pair_has_fold:
                    continue
                start = int(self.offsets[pair_index])
                end = int(self.offsets[pair_index + 1])
                selected_rows.append(np.arange(start, end, dtype=np.int64))
            return np.concatenate(selected_rows)

        selected_rows = []
        for pair_index, (condition_a, condition_p) in enumerate(
            zip(self.anchor_conditions, self.positive_conditions)
        ):
            start = int(self.offsets[pair_index])
            end = int(self.offsets[pair_index + 1])
            a_start, a_end = self._condition_ranges[condition_a]
            p_start, p_end = self._condition_ranges[condition_p]
            anchor_indices = self.anchor_indices[start:end]
            positive_indices = self.positive_indices[start:end]
            valid = (
                (anchor_indices >= a_start)
                & (anchor_indices < a_end)
                & (positive_indices >= p_start)
                & (positive_indices < p_end)
            )
            selected_rows.append(start + np.flatnonzero(valid))

        return np.concatenate(selected_rows).astype(np.int64)

    def __len__(self):
        return len(self._manifest_rows)

    def _sample_negative_index(self, condition, anchor_index):
        """Sample uniformly from guide frames outside the temporal margin."""
        row_start, row_end = self._condition_ranges[condition]
        guide_start = (row_start + self.downsample_step - 1) // self.downsample_step
        guide_end = (row_end + self.downsample_step - 1) // self.downsample_step
        anchor_guide_index = int(anchor_index) // self.downsample_step

        left_end = min(anchor_guide_index - self.negative_margin + 1, guide_end)
        left_count = max(0, left_end - guide_start)
        right_start = max(guide_start, anchor_guide_index + self.negative_margin)
        right_count = max(0, guide_end - right_start)
        candidate_count = left_count + right_count
        if candidate_count == 0:
            raise ValueError(
                f"No valid negative exists for condition '{condition}', "
                f"anchor guide index {anchor_guide_index}, margin {self.negative_margin}"
            )

        choice = int(torch.randint(candidate_count, size=(1,)).item())
        if choice < left_count:
            negative_guide_index = choice
        else:
            negative_guide_index = right_start + choice - left_count
        return negative_guide_index * self.downsample_step

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        manifest_index = int(self._manifest_rows[index])
        pair_index = int(np.searchsorted(self.offsets, manifest_index, side="right") - 1)
        condition_a = self.anchor_conditions[pair_index]
        condition_p = self.positive_conditions[pair_index]
        index_a = int(self.anchor_indices[manifest_index])
        index_p = int(self.positive_indices[manifest_index])

        pair_row = manifest_index - int(self.offsets[pair_index])
        if pair_row % 2:
            condition_a, condition_p = condition_p, condition_a
            index_a, index_p = index_p, index_a
        index_n = self._sample_negative_index(condition_a, index_a)

        return (
            self.states[condition_a][index_a],
            self.forces[condition_a][index_a],
            self.states[condition_p][index_p],
            self.forces[condition_p][index_p],
            self.states[condition_a][index_n],
            self.forces[condition_a][index_n],
        )


def build_triplet_dataloaders(
    manifest_path,
    processed_dir=None,
    batch_size=512,
    val_fraction=0.2,
    num_workers=4,
    fold_condition=None,
):
    """Build the train/validation loaders used by FCML training."""
    train_dataset = DTWTripletDataset(
        manifest_path,
        processed_dir=processed_dir,
        split="train",
        val_fraction=val_fraction,
        fold_condition=fold_condition,
    )
    val_dataset = DTWTripletDataset(
        manifest_path,
        processed_dir=processed_dir,
        split="val",
        val_fraction=val_fraction,
        fold_condition=fold_condition,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader
