#!/usr/bin/env python3
"""Standalone Lightning training, validation, and test flow for FCML."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from config import CHECKPOINTS_DIR, DTW_MANIFEST
from scripts.offline.dtw_triplet_dataset import (
    DTWTripletDataset,
    FEATURE_COLUMNS,
    FORCE_COLUMNS,
    FORCE_SCALE,
)
from scripts.offline.models import PhiNet


BASIS_DIM = 8
INPUT_DIM = 11


def project_spectral_norm(module, bound):
    """Project every linear weight to the paper's per-layer norm bound."""
    if bound <= 0.0:
        return
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                norm = torch.linalg.matrix_norm(layer.weight, ord=2)
                scale = torch.clamp(bound / norm, max=1.0)
                layer.weight.mul_(scale)


class TripletWeightSchedule:
    """Scale triplet loss with exponential or exponential-floor decay."""

    def __init__(self, mode="floor", decay_rate=0.99, floor=0.1):
        if mode not in {"exponential", "floor"}:
            raise ValueError("triplet schedule must be 'exponential' or 'floor'")
        if not 0.0 < decay_rate <= 1.0:
            raise ValueError("triplet decay rate must be in (0, 1]")
        if not 0.0 <= floor <= 1.0:
            raise ValueError("triplet floor must be in [0, 1]")
        self.mode = mode
        self.decay_rate = decay_rate
        self.floor = floor

    def __call__(self, initial_weight, epoch):
        decayed = self.decay_rate ** epoch
        fraction = (
            decayed
            if self.mode == "exponential"
            else self.floor + (1.0 - self.floor) * decayed
        )
        return initial_weight * fraction


def read_flight(path):
    """Read one processed flight into the tensors used by FCML."""
    frame = pd.read_csv(path)
    required = FEATURE_COLUMNS + FORCE_COLUMNS
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    states = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64, copy=True)
    if states[:, 7:11].mean() > 100.0:
        states[:, 7:11] = (states[:, 7:11] - 1500.0) / 500.0
    forces = frame[FORCE_COLUMNS].to_numpy(dtype=np.float64, copy=True) / FORCE_SCALE
    return torch.from_numpy(states), torch.from_numpy(forces)


class FlightEpisodeDataset(Dataset):
    """Create fixed adaptive/training episodes from held-out test flights."""

    def __init__(self, processed_dir, adapt_size=256, train_size=256):
        self.episodes = []
        episode_size = adapt_size + train_size
        paths = sorted(Path(processed_dir).glob("processed_test_*.csv"))
        if not paths:
            raise FileNotFoundError(f"No processed test flights found in {processed_dir}")

        for path in paths:
            states, forces = read_flight(path)
            for start in range(0, len(states) - episode_size + 1, episode_size):
                split = start + adapt_size
                self.episodes.append(
                    (
                        states[start:split],
                        forces[start:split],
                        states[split:start + episode_size],
                        forces[split:start + episode_size],
                    )
                )

        if not self.episodes:
            raise ValueError(
                f"Test flights in {processed_dir} are shorter than one episode "
                f"({adapt_size + train_size} rows)"
            )

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        return self.episodes[index]


class FCMLDataModule(pl.LightningDataModule):
    """Own the train/validation DTW split and held-out test episodes."""

    def __init__(
        self,
        manifest_path,
        processed_dir=None,
        batch_size=512,
        val_fraction=0.2,
        num_workers=4,
        val_seed=20260902,
        adapt_size=256,
        train_size=256,
        fold_condition=None,
    ):
        super().__init__()
        manifest_path = Path(manifest_path)
        processed_dir = (
            Path(processed_dir)
            if processed_dir is not None
            else manifest_path.parent.parent / "processed"
        )
        self.save_hyperparameters()

    def setup(self, stage=None):
        if stage in (None, "fit", "validate"):
            self.train_dataset = DTWTripletDataset(
                self.hparams.manifest_path,
                processed_dir=self.hparams.processed_dir,
                split="train",
                val_fraction=self.hparams.val_fraction,
                fold_condition=self.hparams.fold_condition,
            )
            self.val_dataset = DTWTripletDataset(
                self.hparams.manifest_path,
                processed_dir=self.hparams.processed_dir,
                split="val",
                val_fraction=self.hparams.val_fraction,
                fold_condition=self.hparams.fold_condition,
            )
            val_generator = torch.Generator().manual_seed(self.hparams.val_seed)
            val_order = torch.randperm(
                len(self.val_dataset), generator=val_generator
            ).tolist()
            self.val_dataset = Subset(self.val_dataset, val_order)

        if stage in (None, "test"):
            self.test_dataset = FlightEpisodeDataset(
                self.hparams.processed_dir,
                adapt_size=self.hparams.adapt_size,
                train_size=self.hparams.train_size,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.hparams.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=self.hparams.num_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.hparams.num_workers,
        )


class LeastSquaresTaskLoss(nn.Module):
    """FCML adaptive/training task loss for train and test episodes."""

    def __init__(self, reg_lambda, a_star_norm_limit=0.0):
        super().__init__()
        self.reg_lambda = reg_lambda
        self.a_star_norm_limit = a_star_norm_limit

    def solve(self, phi, target):
        basis_dim = phi.shape[-1]
        identity = torch.eye(basis_dim, device=phi.device, dtype=phi.dtype)
        matrix = phi.transpose(-2, -1) @ phi + self.reg_lambda * identity
        rhs = phi.transpose(-2, -1) @ target
        coefficients = torch.linalg.solve(matrix, rhs)
        if self.a_star_norm_limit > 0.0:
            norm = torch.linalg.matrix_norm(coefficients, ord="fro")
            scale = torch.clamp(self.a_star_norm_limit / norm, max=1.0)
            coefficients = coefficients * scale
        return coefficients

    def forward(self, phi, target):
        if phi.ndim != 2 or phi.shape[0] % 2:
            raise ValueError(
                "Training batches must be an even 2-D adaptive/training tensor"
            )
        phi_adaptive, phi_training = phi.chunk(2)
        target_adaptive, target_training = target.chunk(2)
        coefficients = self.solve(phi_adaptive, target_adaptive)
        return F.mse_loss(phi_training @ coefficients, target_training)

    def episode(self, phi_adapt, target_adapt, phi_train, target_train):
        coefficients = self.solve(phi_adapt, target_adapt)
        return F.mse_loss(phi_train @ coefficients, target_train)


class FeatureTripletLoss(nn.Module):
    """Triplet loss on the learned feature dimensions without the bias term."""

    def __init__(self, margin):
        super().__init__()
        self.loss = nn.TripletMarginLoss(margin=margin, p=2, swap=True)

    def forward(self, phi_a, phi_p, phi_n):
        features = [F.normalize(phi[:, :-1], p=2, dim=1) for phi in (phi_a, phi_p, phi_n)]
        return self.loss(*features)


class FeatureLightningModule(pl.LightningModule):
    """Shared PhiNet, least-squares, regularization, and test behavior."""

    def __init__(
        self,
        lr,
        reg_lambda,
        spectral_norm_bound,
        a_star_norm_limit,
        epochs,
    ):
        super().__init__()
        self.phi_net = PhiNet(INPUT_DIM, BASIS_DIM).double()
        self.task = LeastSquaresTaskLoss(reg_lambda, a_star_norm_limit)
        self.spectral_norm_bound = spectral_norm_bound
        self.epochs = epochs

        for layer in self.phi_net.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)

    def forward(self, states):
        shape = states.shape[:-1]
        features = self.phi_net(states.reshape(-1, states.shape[-1]))
        return features.reshape(*shape, BASIS_DIM)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        project_spectral_norm(self.phi_net, self.spectral_norm_bound)

    def test_step(self, batch, batch_idx):
        adapt_states, adapt_forces, train_states, train_forces = batch
        loss = self.task.episode(
            self(adapt_states),
            adapt_forces,
            self(train_states),
            train_forces,
        )
        self.log("test_mse", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=1e-4,
        )


def export_feature_state(model, path):
    torch.save(
        {"model_state_dict": model.phi_net.state_dict(), "basis_dim": BASIS_DIM},
        path,
    )


class MilestoneSnapshots(pl.Callback):
    """Save feature and Lightning checkpoints at fixed epoch milestones."""

    def __init__(self, checkpoint_dir, prefix, interval=50):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.prefix = prefix
        self.interval = interval

    def on_fit_start(self, trainer, pl_module):
        trainer.save_checkpoint(
            str(self.checkpoint_dir / f"{self.prefix}_epoch_000.ckpt")
        )
        export_feature_state(
            pl_module,
            self.checkpoint_dir / f"{self.prefix}_epoch_000.pth",
        )

    def on_train_epoch_end(self, trainer, pl_module):
        completed_epoch = trainer.current_epoch + 1
        if completed_epoch % self.interval:
            return
        trainer.save_checkpoint(
            str(self.checkpoint_dir / f"{self.prefix}_epoch_{completed_epoch:03d}.ckpt")
        )
        export_feature_state(
            pl_module,
            self.checkpoint_dir / f"{self.prefix}_epoch_{completed_epoch:03d}.pth",
        )


class FCMLObjective(nn.Module):
    """Composite of the physical task loss and cross-wind triplet loss."""

    def __init__(
        self,
        task,
        triplet_margin=0.05,
        lambda_triplet=1.0,
        triplet_schedule="floor",
        triplet_decay_rate=0.99,
        triplet_floor=0.1,
    ):
        super().__init__()
        self.task = task
        self.triplet = FeatureTripletLoss(triplet_margin)
        self.lambda_triplet = lambda_triplet
        self.triplet_weight = TripletWeightSchedule(
            triplet_schedule, triplet_decay_rate, triplet_floor
        )

    def forward(
        self,
        phi_a,
        force_a,
        phi_p,
        force_p,
        phi_n,
        epoch,
    ):
        loss_mse = self.task(phi_a, force_a) + self.task(phi_p, force_p)
        loss_triplet = self.triplet(phi_a, phi_p, phi_n)
        weight = self.triplet_weight(self.lambda_triplet, epoch)
        weighted_triplet = weight * loss_triplet
        return {
            "total": loss_mse + weighted_triplet,
            "mse": loss_mse,
            "triplet": loss_triplet,
            "weighted_triplet": weighted_triplet,
            "lambda": torch.as_tensor(
                weight, device=loss_mse.device, dtype=loss_mse.dtype
            ),
        }


class FCMLLightningModule(FeatureLightningModule):
    """Trainable FCML model with explicit train, validation, and test hooks."""

    def __init__(
        self,
        lr=1e-3,
        lambda_triplet=1.0,
        reg_lambda=1e-4,
        triplet_margin=0.05,
        triplet_schedule="floor",
        triplet_decay_rate=0.99,
        triplet_floor=0.1,
        epochs=300,
        spectral_norm_bound=0.0,
        a_star_norm_limit=0.0,
    ):
        super().__init__(
            lr,
            reg_lambda,
            spectral_norm_bound,
            a_star_norm_limit,
            epochs,
        )
        self.save_hyperparameters()
        self.objective = FCMLObjective(
            self.task,
            triplet_margin,
            lambda_triplet,
            triplet_schedule,
            triplet_decay_rate,
            triplet_floor,
        )

    def compute_training_losses(self, batch):
        state_a, force_a, state_p, force_p, state_n, _ = batch
        return self.objective(
            self(state_a),
            force_a,
            self(state_p),
            force_p,
            self(state_n),
            self.current_epoch,
        )

    def _log_losses(self, losses, mode):
        for name in ("mse", "triplet", "weighted_triplet", "lambda", "total"):
            self.log(
                f"{mode}_{name}",
                losses[name],
                on_step=False,
                on_epoch=True,
                prog_bar=(mode == "train" and name == "mse"),
            )
        if mode == "val":
            self.log("val_score", losses["mse"], on_step=False, on_epoch=True, prog_bar=True)

    def training_step(self, batch, batch_idx):
        losses = self.compute_training_losses(batch)
        self._log_losses(losses, "train")
        return losses["total"]

    def validation_step(self, batch, batch_idx):
        losses = self.compute_training_losses(batch)
        self._log_losses(losses, "val")

def main(args):
    data = FCMLDataModule(
        manifest_path=args.dtw_manifest,
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        val_seed=args.val_seed,
        adapt_size=args.adapt_size,
        train_size=args.train_size,
    )
    model = FCMLLightningModule(
        lr=args.lr,
        lambda_triplet=args.lambda_triplet,
        reg_lambda=args.reg_lambda,
        triplet_schedule=args.triplet_schedule,
        triplet_decay_rate=args.triplet_decay_rate,
        triplet_floor=args.triplet_floor,
        epochs=args.epochs,
        spectral_norm_bound=args.spectral_norm_bound,
        a_star_norm_limit=args.a_star_norm_limit,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        monitor="val_mse",
        dirpath=output_dir,
        filename="fcml-{epoch:03d}-{val_mse:.6f}",
        save_top_k=1,
        mode="min",
    )
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        logger=[
            TensorBoardLogger(
                output_dir, name="tensorboard", default_hp_metric=False
            ),
            CSVLogger(output_dir, name="logs"),
        ],
        callbacks=[checkpoint, MilestoneSnapshots(output_dir, "fcml")],
        gradient_clip_val=0.5,
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data, ckpt_path="best")

    best = FCMLLightningModule.load_from_checkpoint(checkpoint.best_model_path)
    torch.save(
        {"model_state_dict": best.phi_net.state_dict(), "basis_dim": BASIS_DIM},
        output_dir / "best_model.pth",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtw_manifest", type=str, default=DTW_MANIFEST)
    parser.add_argument("--processed_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=CHECKPOINTS_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_seed", type=int, default=20260902)
    parser.add_argument("--adapt_size", type=int, default=256)
    parser.add_argument("--train_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_triplet", type=float, default=1.0)
    parser.add_argument(
        "--triplet_schedule", choices=("floor", "exponential"), default="floor"
    )
    parser.add_argument("--triplet_decay_rate", type=float, default=0.99)
    parser.add_argument("--triplet_floor", type=float, default=0.1)
    parser.add_argument("--reg_lambda", type=float, default=1e-4)
    parser.add_argument("--spectral_norm_bound", type=float, default=0.0)
    parser.add_argument("--a_star_norm_limit", type=float, default=0.0)
    main(parser.parse_args())
