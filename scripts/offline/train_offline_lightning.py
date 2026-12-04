#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train FCML with task loss plus cross-wind DTW-triplet loss."""

import argparse
import os
import sys

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from config import CHECKPOINTS_DIR, DTW_MANIFEST
from scripts.offline.dtw_triplet_dataset import build_triplet_dataloaders


# Global FP64 precision (critical for reg_lambda=1e-5 stability)
torch.set_default_dtype(torch.float64)

BASIS_DIM, INPUT_DIM, FORCE_SCALE = 8, 11, 6.0


# ================== FCML Network (Inline Definition, matches testmodel1 exactly) ==================
# 4-layer architecture: 50->60->50->(BASIS_DIM-1), NO spectral norm.
# The constant bias 1.0 is appended as the final dimension (physical resistance offset).
class PhiNet(nn.Module):
    def __init__(self, input_dim=11, basis_dim=8):
        super(PhiNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 50)
        self.fc2 = nn.Linear(50, 60)
        self.fc3 = nn.Linear(60, 50)
        self.fc4 = nn.Linear(50, basis_dim - 1)

    def forward(self, x):
        out = F.relu(self.fc1(x))
        out = F.relu(self.fc2(out))
        out = F.relu(self.fc3(out))
        out = self.fc4(out)
        bias = torch.ones((out.shape[0], 1), device=out.device, dtype=out.dtype)
        return torch.cat([out, bias], dim=-1)


class NeuralFlyLightning(pl.LightningModule):
    def __init__(self, lr=3e-3, lambda_triplet=1.0, reg_lambda=1e-5, epochs=300):
        super().__init__()
        self.save_hyperparameters()
        self.phi_net = PhiNet(INPUT_DIM, BASIS_DIM)
        self.mse_fn = nn.MSELoss()
        self.triplet_fn = nn.TripletMarginLoss(margin=0.05, p=2, swap=True)

        for module in self.phi_net.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def batch_least_squares(self, phi, target):
        phi_t = phi.t()
        matrix = torch.matmul(phi_t, phi)
        matrix = matrix + self.hparams.reg_lambda * torch.eye(
            BASIS_DIM, device=self.device, dtype=torch.float64
        )
        rhs = torch.matmul(phi_t, target)
        try:
            return torch.linalg.solve(matrix, rhs)
        except RuntimeError:
            return torch.linalg.lstsq(matrix, rhs).solution

    def compute_loss(self, batch):
        """Compute task and triplet losses without Lightning side effects."""
        state_a, force_a, state_p, force_p, state_n, _ = batch

        phi_a = self.phi_net(state_a)
        phi_p = self.phi_net(state_p)
        phi_n = self.phi_net(state_n)

        split = state_a.shape[0] // 2
        a_star_a = self.batch_least_squares(phi_a[:split], force_a[:split])
        a_star_p = self.batch_least_squares(phi_p[:split], force_p[:split])

        pred_a = torch.matmul(phi_a[split:], a_star_a)
        pred_p = torch.matmul(phi_p[split:], a_star_p)
        loss_task = self.mse_fn(pred_a, force_a[split:]) + self.mse_fn(
            pred_p, force_p[split:]
        )

        # A/P are aligned states from two distinct wind domains; N is a
        # temporally distant state sampled from the anchor domain.
        phi_a_norm = F.normalize(phi_a[:, :-1], p=2, dim=1)
        phi_p_norm = F.normalize(phi_p[:, :-1], p=2, dim=1)
        phi_n_norm = F.normalize(phi_n[:, :-1], p=2, dim=1)
        loss_triplet = self.triplet_fn(phi_a_norm, phi_p_norm, phi_n_norm)

        decay_rate = 0.85
        current_lambda = self.hparams.lambda_triplet * (decay_rate ** self.current_epoch)
        total_loss = loss_task + current_lambda * loss_triplet

        return {
            "total": total_loss,
            "mse": loss_task,
            "triplet": loss_triplet,
            "lambda": current_lambda,
        }

    def shared_step(self, batch, mode="train"):
        losses = self.compute_loss(batch)

        self.log(f"{mode}_mse", losses["mse"], on_step=False, on_epoch=True, prog_bar=(mode == "train"))
        self.log(f"{mode}_trip", losses["triplet"], on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{mode}_lambda", losses["lambda"], on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{mode}_total", losses["total"], on_step=False, on_epoch=True, prog_bar=False)

        if mode == "val":
            self.log("val_score", losses["mse"], on_step=False, on_epoch=True, prog_bar=True)
        return losses["total"]

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, mode="train")

    def validation_step(self, batch, batch_idx):
        self.shared_step(batch, mode="val")

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.hparams.epochs, eta_min=1e-7
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def main(args):
    train_loader, val_loader = build_triplet_dataloaders(
        args.dtw_manifest,
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
    )

    model = NeuralFlyLightning(
        lr=args.lr, lambda_triplet=args.lambda_triplet, epochs=args.epochs
    )
    os.makedirs(args.output_dir, exist_ok=True)

    tb_logger = TensorBoardLogger(args.output_dir, name="lightning_logs")
    csv_logger = CSVLogger(args.output_dir, name="lightning_logs")
    checkpoint_callback = ModelCheckpoint(
        monitor="val_score",
        dirpath=args.output_dir,
        filename="neural_fly_best",
        save_top_k=1,
        mode="min",
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        logger=[tb_logger, csv_logger],
        callbacks=[checkpoint_callback],
        accelerator="auto",
        devices=1,
        gradient_clip_val=0.5,
    )
    trainer.fit(model, train_loader, val_loader)

    best_pl_model = NeuralFlyLightning.load_from_checkpoint(checkpoint_callback.best_model_path)
    torch.save(
        {"model_state_dict": best_pl_model.phi_net.state_dict(), "basis_dim": BASIS_DIM},
        os.path.join(args.output_dir, "best_model.pth"),
    )
    print(f"[Done] Best model saved to: {os.path.join(args.output_dir, 'best_model.pth')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtw_manifest",
        "--dtw_csv",
        dest="dtw_manifest",
        type=str,
        default=DTW_MANIFEST,
        help="Compact DTW alignment manifest (.npz). --dtw_csv is a legacy alias.",
    )
    parser.add_argument("--processed_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=CHECKPOINTS_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lambda_triplet", type=float, default=1.0)
    main(parser.parse_args())
