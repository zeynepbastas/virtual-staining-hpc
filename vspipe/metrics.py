"""Quality metrics: mean squared error and structural similarity against the real fluorescence.

Three things can be scored, always against the ground truth fluorescence of a field:

    --weights model.pt     run our U-Net through the normal tiling pipeline, then score
    --reference            the dataset's own PREDICTED images (the original Google model),
                           a baseline, never our result
    --images DIR           PNGs written earlier by vspipe.run (DIR/<field>.png)

Scores go to results/quality.csv, one row per field, so they are traceable like timings.
Only use the 3 test fields for the numbers in the paper; the training fields were seen
by the model.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

from .data import (
    DEFAULT_DATA_DIR,
    Field,
    find_fields,
    load_brightfield,
    load_fluorescence,
    load_reference_prediction,
    load_two_channel,
    normalize,
    select_fields,
)
from .model import get_model
from .process import resolve_device, run_tiles
from .tiling import tile, untile

QUALITY_COLUMNS = ["source", "field", "well", "mse", "ssim", "mse_green", "mse_blue", "ssim_green", "ssim_blue", "timestamp"]
REPO_ROOT = Path(__file__).resolve().parent.parent


def mse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((prediction.astype(np.float64) - truth.astype(np.float64)) ** 2))


def ssim(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Structural similarity of one (H, W) channel, values in [0, 1]."""
    return float(structural_similarity(truth, prediction, data_range=1.0))


def score(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Both inputs are (2, H, W) float32 in [0, 1], channel 0 green and channel 1 blue."""
    if prediction.shape != truth.shape:
        raise ValueError(f"shape mismatch: prediction {prediction.shape}, truth {truth.shape}")
    per_channel = {
        "mse_green": mse(prediction[0], truth[0]),
        "mse_blue": mse(prediction[1], truth[1]),
        "ssim_green": ssim(prediction[0], truth[0]),
        "ssim_blue": ssim(prediction[1], truth[1]),
    }
    return {
        "mse": mse(prediction, truth),
        "ssim": (per_channel["ssim_green"] + per_channel["ssim_blue"]) / 2,
        **per_channel,
    }


def predict_field(field: Field, model, device, batch: int, tile_size: int, overlap: int) -> np.ndarray:
    """Full prediction for one field through the same tiling path as vspipe.run."""
    stack = load_brightfield(field)
    tiles, coords = tile(stack, tile_size, overlap)
    preds, _ = run_tiles(model, tiles, device, batch)
    return untile(preds, coords, stack.shape[1], stack.shape[2], overlap)


def write_quality_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUALITY_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in QUALITY_COLUMNS})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="score predictions against the real fluorescence")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--fields", nargs="+", default=["test0", "test1", "test2"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", help="checkpoint path (or 'random' as a sanity check)")
    source.add_argument("--reference", action="store_true", help="score the dataset's own predictions")
    source.add_argument("--images", type=Path, help="directory with <field>.png files from vspipe.run")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "quality.csv")
    args = parser.parse_args(argv)

    fields = select_fields(find_fields(args.data), args.fields)
    model = device = None
    if args.weights:
        device = resolve_device(args.device)
        model = get_model(args.weights)
        label = args.weights
    elif args.reference:
        label = "reference_isl"
    else:
        label = f"images:{args.images}"

    print(f"{'field':8s} {'well':8s} {'mse':>9s} {'ssim':>7s} {'ssim_g':>7s} {'ssim_b':>7s}")
    for field in fields:
        truth = normalize(load_fluorescence(field))
        if model is not None:
            prediction = predict_field(field, model, device, args.batch, args.tile, args.overlap)
        elif args.reference:
            prediction = normalize(load_reference_prediction(field))
        else:
            prediction = normalize(load_two_channel(args.images / f"{field.id}.png"))
        result = score(prediction, truth)
        write_quality_row(args.out, {
            "source": label, "field": field.id, "well": field.well,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **{k: f"{v:.6f}" for k, v in result.items()},
        })
        print(f"{field.id:8s} {field.well:8s} {result['mse']:9.5f} {result['ssim']:7.4f} "
              f"{result['ssim_green']:7.4f} {result['ssim_blue']:7.4f}")
    print(f"rows appended to {args.out}")


if __name__ == "__main__":
    main()
