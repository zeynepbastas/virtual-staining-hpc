"""Reference training script: shows how a checkpoint that the pipeline can load is made.

Somesh owns the real training; this file is the contract, in runnable form:

  * uses the SAME modules as inference (`data.normalize`, `model.UNet`, `tiling`), so the
    checkpoint loads in `vspipe.run` and `vspipe.metrics` without any mismatch
  * trains only on `train*` fields; the 3 `test*` fields are never touched
  * the validation split comes out of the training fields (default: the last 3)
  * saves with `model.save_checkpoint`, which stores the architecture config in the file

Training data are random tile-sized crops from the training fields, with random flips.
Each epoch draws a fixed number of crops per field. It is deliberately simple: the course
project is about inference performance, not about the best possible model.

    python -m vspipe.train --data ../vs_dataset --epochs 20 --out checkpoints/model.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import DEFAULT_DATA_DIR, Field, find_fields, load_brightfield, load_fluorescence, normalize
from .model import DEFAULT_BASE_WIDTH, DEFAULT_DEPTH, UNet, count_parameters, save_checkpoint
from .process import resolve_device, run_tiles
from .tiling import tile, untile

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_pairs(fields: list[Field]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Whole fields in memory as (input uint8 (13, H, W), target uint8 (2, H, W))."""
    pairs = []
    for field in fields:
        pairs.append((load_brightfield(field), load_fluorescence(field)))
        print(f"loaded {field.id} ({field.well}) {pairs[-1][0].shape[1]}x{pairs[-1][0].shape[2]}")
    return pairs


def random_crops(pairs, crops_per_field: int, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random size x size crops with random flips. Returns float32 batches in [0, 1]."""
    xs, ys = [], []
    for stack, target in pairs:
        _, height, width = stack.shape
        for _ in range(crops_per_field):
            y = int(rng.integers(0, height - size + 1))
            x = int(rng.integers(0, width - size + 1))
            crop_x = stack[:, y : y + size, x : x + size]
            crop_y = target[:, y : y + size, x : x + size]
            if rng.random() < 0.5:
                crop_x, crop_y = crop_x[:, :, ::-1], crop_y[:, :, ::-1]
            if rng.random() < 0.5:
                crop_x, crop_y = crop_x[:, ::-1, :], crop_y[:, ::-1, :]
            xs.append(np.ascontiguousarray(crop_x))
            ys.append(np.ascontiguousarray(crop_y))
    return normalize(np.stack(xs)), normalize(np.stack(ys))


def validate(model: UNet, pairs, device, size: int, overlap: int, batch: int) -> float:
    """Mean squared error over whole validation fields, through the real tiling path."""
    errors = []
    for stack, target in pairs:
        tiles, coords = tile(stack, size, overlap)
        preds, _ = run_tiles(model, tiles, device, batch)
        prediction = untile(preds, coords, stack.shape[1], stack.shape[2], overlap)
        errors.append(float(np.mean((prediction - normalize(target)) ** 2)))
    return float(np.mean(errors))


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="train the small U-Net on the training fields")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-fields", type=int, default=3, help="how many training fields to hold out")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--crops-per-field", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--base-width", type=int, default=DEFAULT_BASE_WIDTH)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "checkpoints" / "model.pt")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    fields = find_fields(args.data)
    train_fields = [f for f in fields.values() if f.split == "train"]
    if len(train_fields) <= args.val_fields:
        raise ValueError(f"need more than {args.val_fields} training fields, found {len(train_fields)}")
    val_fields = train_fields[-args.val_fields :] if args.val_fields else []
    train_fields = train_fields[: len(train_fields) - args.val_fields]
    print(f"training on {[f.id for f in train_fields]}, validating on {[f.id for f in val_fields]}; test fields untouched")

    train_pairs = load_pairs(train_fields)
    val_pairs = load_pairs(val_fields)

    model = UNet(base_width=args.base_width, depth=args.depth).to(device)
    print(f"model: {count_parameters(model):,} parameters, config {model.config}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        xs, ys = random_crops(train_pairs, args.crops_per_field, args.tile, rng)
        order = rng.permutation(len(xs))
        total, n_batches = 0.0, 0
        for start in range(0, len(order), args.batch):
            idx = order[start : start + args.batch]
            x = torch.from_numpy(xs[idx]).to(device)
            y = torch.from_numpy(ys[idx]).to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
            n_batches += 1
        model.eval()
        val = validate(model, val_pairs, device, args.tile, args.overlap, args.batch) if val_pairs else float("nan")
        print(f"epoch {epoch:3d}  train mse {total / n_batches:.5f}  val mse {val:.5f}  ({time.perf_counter() - t0:.1f} s)")
        if not val_pairs or val < best:
            best = val
            save_checkpoint(model, args.out)
    print(f"best validation mse {best:.5f}; checkpoint at {args.out}")
    return args.out


if __name__ == "__main__":
    main()
