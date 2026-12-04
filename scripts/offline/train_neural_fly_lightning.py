#!/usr/bin/env python3
"""Independent Neural-Fly DAIML training with shared FCML components."""

import argparse
import json
from pathlib import Path
import sys

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


PROJECT_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "config.py").is_file()
    and (parent / "scripts" / "offline").is_dir()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DIR
from scripts.offline.fcml_lightning import (
    BASIS_DIM,
    FeatureLightningModule,
    FlightEpisodeDataset,
    MilestoneSnapshots,
    read_flight,
    export_feature_state,
)
from scripts.offline.models import DomainDiscriminator, grad_reverse


class NeuralFlyDataset(Dataset):
    """Concatenate the six processed training flights with domain labels."""

    def __init__(self, processed_dir):
        paths = sorted(Path(processed_dir).glob("processed_train_*wind.csv"))
        if not paths:
            raise FileNotFoundError(f"No processed training flights found in {processed_dir}")

        states = []
        forces = []
        labels = []
        for domain, path in enumerate(paths):
            flight_states, flight_forces = read_flight(path)
            states.append(flight_states)
            forces.append(flight_forces)
            labels.extend([domain] * len(flight_states))

        self.states = torch.cat(states)
        self.forces = torch.cat(forces)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.num_domains = len(paths)
        self.conditions = [
            path.stem[len("processed_train_"):] for path in paths
        ]

    def __len__(self):
        return len(self.states)

    def __getitem__(self, index):
        return self.states[index], self.forces[index], self.labels[index]


class NeuralFlyDataModule(pl.LightningDataModule):
    """Provide reproducible train/validation data and held-out test episodes."""

    def __init__(
        self,
        processed_dir,
        batch_size=512,
        val_fraction=0.2,
        val_seed=20260903,
        num_workers=0,
        adapt_size=256,
        train_size=256,
        fold_condition=None,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage=None):
        if stage in (None, "fit", "validate"):
            full_dataset = NeuralFlyDataset(self.hparams.processed_dir)
            self.num_domains = full_dataset.num_domains
            if self.hparams.fold_condition is None:
                generator = torch.Generator().manual_seed(self.hparams.val_seed)
                order = torch.randperm(len(full_dataset), generator=generator).tolist()
                split = int(len(order) * (1.0 - self.hparams.val_fraction))
                train_indices = order[:split]
                val_indices = order[split:]
            else:
                holdout = full_dataset.conditions.index(self.hparams.fold_condition)
                train_indices = torch.where(full_dataset.labels != holdout)[0].tolist()
                val_indices = torch.where(full_dataset.labels == holdout)[0].tolist()
            self.train_dataset = Subset(full_dataset, train_indices)
            self.val_dataset = Subset(full_dataset, val_indices)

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


class NeuralFlyLightningModule(FeatureLightningModule):
    """DAIML-style Neural-Fly objective on the shared FCML feature basis."""

    def __init__(
        self,
        num_domains=6,
        lr=1e-3,
        lambda_adv=0.1,
        reg_lambda=1e-4,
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
        self.discriminator = DomainDiscriminator(BASIS_DIM, num_domains).double()
        self.adversarial_loss = nn.CrossEntropyLoss()

    def compute_losses(self, batch):
        states, forces, domain_labels = batch
        phi = self(states)
        loss_mse = self.task(phi, forces)
        domain_predictions = self.discriminator(grad_reverse(phi, alpha=1.0))
        loss_adv = self.adversarial_loss(domain_predictions, domain_labels)
        weighted_adv = self.hparams.lambda_adv * loss_adv
        return {
            "total": loss_mse + weighted_adv,
            "mse": loss_mse,
            "adv": loss_adv,
            "weighted_adv": weighted_adv,
        }

    def _log_losses(self, losses, mode):
        for name in ("mse", "adv", "weighted_adv", "total"):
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
        losses = self.compute_losses(batch)
        self._log_losses(losses, "train")
        return losses["total"]

    def validation_step(self, batch, batch_idx):
        losses = self.compute_losses(batch)
        self._log_losses(losses, "val")


def run(args):
    pl.seed_everything(args.seed, workers=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir()

    data = NeuralFlyDataModule(
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        val_seed=args.val_seed,
        num_workers=args.num_workers,
        adapt_size=args.adapt_size,
        train_size=args.train_size,
        fold_condition=args.fold_condition,
    )
    data.setup(stage="fit")
    model = NeuralFlyLightningModule(
        num_domains=data.num_domains,
        lr=args.lr,
        lambda_adv=args.lambda_adv,
        reg_lambda=args.reg_lambda,
        epochs=args.epochs,
        spectral_norm_bound=args.spectral_norm_bound,
        a_star_norm_limit=args.a_star_norm_limit,
    )
    checkpoint = ModelCheckpoint(
        monitor="val_mse",
        dirpath=checkpoint_dir,
        filename="neural-fly-best-{epoch:03d}-{val_mse:.6f}",
        save_top_k=1,
        save_last=True,
        mode="min",
    )
    callbacks = [checkpoint, MilestoneSnapshots(checkpoint_dir, "neural_fly")]
    if args.early_stop_patience is not None:
        callbacks.append(
            EarlyStopping(
                monitor="val_mse",
                min_delta=1e-6,
                patience=args.early_stop_patience,
                mode="min",
            )
        )
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="cpu",
        devices=1,
        logger=[
            TensorBoardLogger(
                save_dir=output_dir,
                name="tensorboard",
                default_hp_metric=False,
            ),
            CSVLogger(save_dir=output_dir, name="logs"),
        ],
        callbacks=callbacks,
        gradient_clip_val=0.5,
        enable_progress_bar=False,
        limit_train_batches=(
            args.limit_train_batches
            if args.limit_train_batches is not None
            else 1.0
        ),
        limit_val_batches=(
            args.limit_val_batches
            if args.limit_val_batches is not None
            else 1.0
        ),
        limit_test_batches=(
            args.limit_test_batches
            if args.limit_test_batches is not None
            else 1.0
        ),
    )
    trainer.fit(model, datamodule=data)
    trainer.save_checkpoint(str(checkpoint_dir / "neural_fly_final.ckpt"))
    export_feature_state(model, checkpoint_dir / "neural_fly_final.pth")
    best_model = NeuralFlyLightningModule.load_from_checkpoint(
        checkpoint.best_model_path,
        map_location="cpu",
        weights_only=False,
    )
    export_feature_state(best_model, checkpoint_dir / "neural_fly_best.pth")
    test_results = []
    if not args.skip_test:
        test_results = trainer.test(
            model,
            datamodule=data,
            ckpt_path=checkpoint.best_model_path,
            verbose=False,
            weights_only=False,
        )
    (output_dir / "experiment_config.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8"
    )
    if not args.skip_test:
        (output_dir / "test_results.json").write_text(
            json.dumps(test_results, indent=2, default=float) + "\n",
            encoding="utf-8",
        )
    print(f"Experiment outputs: {output_dir}")
    return test_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_dir", type=Path, default=Path(PROCESSED_DIR))
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT
        / "results/experiments/neural_fly_lightning_20260903",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--val_seed", type=int, default=20260903)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--fold_condition", type=str, default=None)
    parser.add_argument("--adapt_size", type=int, default=256)
    parser.add_argument("--train_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_adv", type=float, default=0.1)
    parser.add_argument("--reg_lambda", type=float, default=1e-4)
    parser.add_argument("--spectral_norm_bound", type=float, default=0.0)
    parser.add_argument("--a_star_norm_limit", type=float, default=0.0)
    parser.add_argument("--limit_train_batches", type=int, default=None)
    parser.add_argument("--limit_val_batches", type=int, default=None)
    parser.add_argument("--limit_test_batches", type=int, default=None)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=None)
    run(parser.parse_args())
