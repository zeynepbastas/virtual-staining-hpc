"""Figure for slides and paper: brightfield plane, our prediction, real fluorescence, side by side.

    python -m vspipe.triple --data ../vs_dataset --field test0 \
        --prediction results/images/zeynep/end_to_end/test0.png

Top row is the whole field, bottom row a center crop. Prediction and ground truth get the
same per-channel display stretch (taken from the ground truth), so brightness is comparable.
The stretch is for display only; metrics use the raw values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import DEFAULT_DATA_DIR, find_fields, load_fluorescence, load_two_channel, read_channel, select_fields

REPO_ROOT = Path(__file__).resolve().parent.parent


def stretch(two_channel: np.ndarray, high: np.ndarray) -> np.ndarray:
    """(2, H, W) uint8 to (H, W, 3) float RGB in [0, 1], green and blue divided by `high`."""
    scaled = two_channel.astype(np.float32) / high[:, None, None]
    rgb = np.zeros((two_channel.shape[1], two_channel.shape[2], 3), dtype=np.float32)
    rgb[..., 1] = np.clip(scaled[0], 0.0, 1.0)
    rgb[..., 2] = np.clip(scaled[1], 0.0, 1.0)
    return rgb


def display_high(truth: np.ndarray, percentile: float) -> np.ndarray:
    """Per-channel display maximum from the ground truth, never below 1 gray level."""
    return np.maximum(np.percentile(truth.reshape(2, -1), percentile, axis=1), 1.0).astype(np.float32)


def center_crop(image: np.ndarray, size: int) -> tuple[slice, slice]:
    height, width = image.shape[-2], image.shape[-1]
    size = min(size, height, width)
    top, left = (height - size) // 2, (width - size) // 2
    return slice(top, top + size), slice(left, left + size)


def make_triple(
    brightfield: np.ndarray, prediction: np.ndarray, truth: np.ndarray, out: Path, title: str,
    crop: int = 512, percentile: float = 99.5,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not (brightfield.shape == prediction.shape[1:] == truth.shape[1:]):
        raise ValueError(f"shape mismatch: {brightfield.shape}, {prediction.shape}, {truth.shape}")
    high = display_high(truth, percentile)
    rows, cols = center_crop(brightfield, crop)
    panels = [
        ("Brightfield (input, one z plane)", brightfield, "gray"),
        ("Our U-Net prediction", stretch(prediction, high), None),
        ("Real fluorescence (ground truth)", stretch(truth, high), None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for column, (label, image, cmap) in enumerate(panels):
        axes[0, column].imshow(image, cmap=cmap)
        axes[0, column].set_title(label, fontsize=13)
        axes[1, column].imshow(image[rows, cols], cmap=cmap)
        axes[1, column].set_title(f"center crop {rows.stop - rows.start} px", fontsize=10)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(f"{title}   (green = neurons, blue = nuclei; same display stretch for prediction and truth)",
                 fontsize=11)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="brightfield / prediction / ground truth figure")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--field", default="test0")
    parser.add_argument("--prediction", type=Path, required=True, help="predicted PNG written by vspipe.run")
    parser.add_argument("--plane", type=int, default=6, help="brightfield z plane to show (0..12)")
    parser.add_argument("--crop", type=int, default=512)
    parser.add_argument("--out", type=Path, default=None, help="default results/figures/triple_<field>.png")
    args = parser.parse_args(argv)

    field = select_fields(find_fields(args.data), [args.field])[0]
    brightfield = read_channel(field.brightfield[args.plane], 0)
    prediction = load_two_channel(args.prediction)
    truth = load_fluorescence(field)
    out = args.out or REPO_ROOT / "results" / "figures" / f"triple_{field.id}.png"
    title = f"{field.id} ({field.split}/{field.well}), z plane {args.plane}"
    print(f"wrote {make_triple(brightfield, prediction, truth, out, title, crop=args.crop)}")


if __name__ == "__main__":
    main()
