#!/usr/bin/env python3
"""Train the shared FCML backbone with the triplet term removed."""

import argparse
import json
from pathlib import Path
import sys

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger


PROJECT_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "config.py").is_file()
    and (parent / "scripts" / "offline").is_dir()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DIR
from scripts.offline.dtw_triplet_dataset import DTWTripletDataset
from scripts.offline.fcml_lightning import (
    FCMLDataModule,
    FeatureLightningModule,
    MilestoneSnapshots,
    export_feature_state,
)


class NoTripletLightningModule(FeatureLightningModule):
    """Use the FCML adaptive task loss without the triplet regularizer."""

    def __init__(
        self,
        lr=1e-3,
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

    def compute_losses(self, batch):
        state_a, force_a, state_p, force_p, _, _ = batch
        loss_mse = self.task(self(state_a), force_a) + self.task(
            self(state_p), force_p
        )
        return {"total": loss_mse, "mse": loss_mse}

    def _log_losses(self, losses, mode):
        for name in ("mse", "total"):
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

    data = FCMLDataModule(
        manifest_path=args.manifest,
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        val_seed=args.val_seed,
        adapt_size=args.adapt_size,
        train_size=args.train_size,
        fold_condition=args.fold_condition,
    )
    data.setup(stage="fit")
    if not isinstance(data.train_dataset, DTWTripletDataset):
        raise TypeError("No-triplet training requires DTWTripletDataset")

    model = NoTripletLightningModule(
        lr=args.lr,
        reg_lambda=args.reg_lambda,
        epochs=args.epochs,
        spectral_norm_bound=args.spectral_norm_bound,
        a_star_norm_limit=args.a_star_norm_limit,
    )
    checkpoint = ModelCheckpoint(
        monitor="val_mse",
        dirpath=checkpoint_dir,
        filename="no-triplet-best-{epoch:03d}-{val_mse:.6f}",
        save_top_k=1,
        save_last=True,
        mode="min",
    )
    callbacks = [checkpoint, MilestoneSnapshots(checkpoint_dir, "no_triplet")]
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
    )
    trainer.fit(model, datamodule=data)
    trainer.save_checkpoint(str(checkpoint_dir / "no_triplet_final.ckpt"))
    export_feature_state(model, checkpoint_dir / "no_triplet_final.pth")
    best_model = NoTripletLightningModule.load_from_checkpoint(
        checkpoint.best_model_path,
        map_location="cpu",
        weights_only=False,
    )
    export_feature_state(best_model, checkpoint_dir / "no_triplet_best.pth")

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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--processed_dir", type=Path, default=Path(PROCESSED_DIR))
    parser.add_argument("--output_dir", type=Path, required=True)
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
    parser.add_argument("--reg_lambda", type=float, default=1e-4)
    parser.add_argument("--spectral_norm_bound", type=float, default=0.0)
    parser.add_argument("--a_star_norm_limit", type=float, default=0.0)
    parser.add_argument("--limit_train_batches", type=int, default=None)
    parser.add_argument("--limit_val_batches", type=int, default=None)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=None)
    run(parser.parse_args())
