"""Post-training checks and the handoff package (Somesh). Training-split fields only; test fields are refused.

    python -m vspipe.checks data-panel      --data ../vs_dataset --field train0 --out-dir DIR
    python -m vspipe.checks direct-vs-tiled --data ../vs_dataset --checkpoint best.pt --field train19 --out-dir DIR
    python -m vspipe.checks pipeline-png    --data ../vs_dataset --checkpoint best.pt --field train19 --png PNG --out-dir DIR
    python -m vspipe.checks handoff         --checkpoint best.pt --run-dir RUN --out-dir DIR

direct-vs-tiled: the same trained model applied to one large crop in a single forward pass versus
through the shared tiler (256 tiles, 16 overlap, 224 cores). Differences show where the halo does
not cover the receptive field / BatchNorm context, concentrated on the stitched core boundaries.

pipeline-png: vspipe.run writes a rounded uint8 PNG; it must agree with the float prediction of
vspipe.metrics.predict_field within half a gray level (1/510) per pixel, the PNG quantization.

handoff: copies the checkpoint, records its sha256 and config, and writes a fixed seeded uint8 input
tile with its expected output so anyone can check a fresh load (CPU, atol 1e-5).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .data import DEFAULT_DATA_DIR, find_fields, load_brightfield, load_fluorescence, load_two_channel, normalize
from .metrics import predict_field
from .model import load_checkpoint
from .preflight import sha256_file
from .process import resolve_device, run_tiles
from .tiling import tile, tile_stride, untile

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDOFF_ATOL = 1e-5


def _train_field(data: Path, field_id: str):
    field = find_fields(data.resolve())[field_id]
    if field.split != "train":
        raise ValueError(f"{field_id} is a {field.split} field; these checks use training-split fields only")
    return field


def _new_dir(path: Path) -> Path:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"{path} exists; use a new directory")
    path.mkdir(parents=True)
    return path


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))
    print(json.dumps(obj, indent=1))


def data_panel(args) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    field = _train_field(args.data, args.field)
    out = _new_dir(args.out_dir)
    stack, target = load_brightfield(field), load_fluorescence(field)
    fig, axes = plt.subplots(1, 5, figsize=(26, 5.5))
    for ax, (title, image) in zip(axes, [("brightfield z=0", stack[0]), ("brightfield z=6", stack[6]),
                                         ("brightfield z=12", stack[12]), ("true green (neurons)", target[0]),
                                         ("true blue (nuclei)", target[1])]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{title}\nmin {image.min()} max {image.max()} mean {image.mean():.1f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{field.id} ({field.well}) raw uint8, fixed 0..255 scale, decoded with Pillow", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"{field.id}_data_panel.png", dpi=90)
    plt.close(fig)
    result = {"field": field.id, "well": field.well, "shape_input": list(stack.shape), "shape_target": list(target.shape),
              "panel": str(out / f"{field.id}_data_panel.png")}
    _write_json(out / "data_panel.json", result)
    return result


def direct_vs_tiled(args) -> dict:
    field = _train_field(args.data, args.field)
    out = _new_dir(args.out_dir)
    model = load_checkpoint(args.checkpoint, map_location="cpu")
    device = resolve_device(args.device)
    stack = load_brightfield(field)
    size = args.size - args.size % 4  # depth 2 needs multiples of 4
    _, height, width = stack.shape
    y0, x0 = (height - size) // 2, (width - size) // 2
    crop = np.ascontiguousarray(stack[:, y0 : y0 + size, x0 : x0 + size])

    model = model.to(device).eval()
    with torch.inference_mode():
        direct = model(torch.from_numpy(normalize(crop[None])).to(device)).cpu().numpy()[0]
    tiles, coords = tile(crop, args.tile, args.overlap)  # uint8 in; run_tiles normalizes once
    preds, _ = run_tiles(model, tiles, device, args.batch)
    tiled = untile(preds, coords, size, size, args.overlap)
    diff = np.abs(direct - tiled)

    stride = tile_stride(args.tile, args.overlap)
    seam = np.zeros((size, size), bool)
    for b in range(stride, size, stride):  # core boundaries of the stitched image, +-2 px
        seam[max(b - 2, 0) : b + 2, :] = True
        seam[:, max(b - 2, 0) : b + 2] = True
    result = {
        "field": field.id, "well": field.well, "crop_yx_size": [y0, x0, size], "tile": args.tile, "overlap": args.overlap,
        "checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": sha256_file(args.checkpoint),
        "device": str(device),
        "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
        "mean_abs_diff_near_core_boundaries": float(diff[:, seam].mean()),
        "mean_abs_diff_away_from_boundaries": float(diff[:, ~seam].mean()),
        "per_channel_mean_abs_diff_green_blue": [float(diff[0].mean()), float(diff[1].mean())],
        "fraction_pixels_diff_over_1_gray_level": float((diff > 1 / 255).mean()),
    }
    np.save(out / "abs_diff.npy", diff.astype(np.float32))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for c, name in enumerate(("green", "blue")):
        im = axes[c].imshow(diff[c], cmap="magma", vmin=0, vmax=max(float(diff.max()), 1e-6))
        axes[c].set_title(f"|direct - tiled| {name}, mean {diff[c].mean():.2e}", fontsize=9)
        axes[c].axis("off")
        fig.colorbar(im, ax=axes[c], fraction=0.046)
    fig.suptitle(f"{field.id} ({field.well}) {size}x{size} crop: one forward pass vs tile {args.tile} / overlap {args.overlap}")
    fig.tight_layout()
    fig.savefig(out / "direct_vs_tiled.png", dpi=90)
    plt.close(fig)
    _write_json(out / "direct_vs_tiled.json", result)
    return result


def pipeline_png(args) -> dict:
    field = _train_field(args.data, args.field)
    out = _new_dir(args.out_dir)
    model = load_checkpoint(args.checkpoint, map_location="cpu")
    float_pred = predict_field(field, model, resolve_device(args.device), args.batch, args.tile, args.overlap)
    png = normalize(load_two_channel(args.png))
    if png.shape != float_pred.shape:
        raise ValueError(f"shape mismatch: pipeline PNG {png.shape}, float prediction {float_pred.shape}")
    diff = np.abs(png - float_pred)
    truth = normalize(load_fluorescence(field))
    result = {
        "field": field.id, "well": field.well, "png": str(Path(args.png).resolve()), "png_sha256": sha256_file(args.png),
        "checkpoint_sha256": sha256_file(args.checkpoint), "shape": list(png.shape),
        "max_abs_diff_png_vs_float": float(diff.max()), "allowed_quantization": 0.5 / 255 + 1e-6,
        "mse_float_vs_truth": float(np.mean((float_pred.astype(np.float64) - truth) ** 2)),
        "mse_png_vs_truth": float(np.mean((png.astype(np.float64) - truth) ** 2)),
    }
    result["passed"] = result["max_abs_diff_png_vs_float"] <= result["allowed_quantization"]
    _write_json(out / "pipeline_png.json", result)
    return result


def handoff(args) -> dict:
    run_dir = args.run_dir.resolve()
    best = json.loads((run_dir / "best.json").read_text())
    sha = sha256_file(args.checkpoint)
    if sha != best["sha256"]:
        raise RuntimeError(f"{args.checkpoint} is not the validation-selected checkpoint of {run_dir}")
    out = _new_dir(args.out_dir)
    shutil.copyfile(args.checkpoint, out / "model.pt")
    assert sha256_file(out / "model.pt") == sha
    model = load_checkpoint(out / "model.pt", map_location="cpu")
    fixed = np.random.default_rng(438).integers(0, 256, (1, 13, 256, 256), dtype=np.uint8)
    expected, _ = run_tiles(model, fixed, torch.device("cpu"), 1)
    np.save(out / "fixed_input_uint8.npy", fixed)
    np.save(out / "expected_output_float32.npy", expected)
    code = (f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import numpy as np, torch; "
            "from vspipe.model import load_checkpoint; from vspipe.process import run_tiles; "
            f"m = load_checkpoint({str(out / 'model.pt')!r}, map_location='cpu'); "
            f"y, _ = run_tiles(m, np.load({str(out / 'fixed_input_uint8.npy')!r}), torch.device('cpu'), 1); "
            f"e = np.load({str(out / 'expected_output_float32.npy')!r}); print(float(np.abs(y - e).max()))")
    fresh = float(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip())
    for name in ("best.json", "data_manifest.json", "run_manifest.json", "log.jsonl", "status.json", "invocations.jsonl"):
        if (run_dir / name).exists():
            shutil.copyfile(run_dir / name, out / name)
    result = {
        "checkpoint": "model.pt", "sha256": sha, "config": model.config, "model_state": "trained",
        "selected_epoch": best["epoch"], "validation_mse_mean": best["validation_mse_mean"],
        "fixed_input": "fixed_input_uint8.npy, numpy default_rng(438).integers(0, 256, (1, 13, 256, 256), uint8)",
        "expected_output": "expected_output_float32.npy = run_tiles(model, fixed_input, cpu, batch 1)",
        "fresh_process_max_abs_diff": fresh, "tolerance_atol": HANDOFF_ATOL, "passed": fresh <= HANDOFF_ATOL,
        "contract": {
            "input": "(N, 13, H, W) brightfield planes z=0..12 in numeric order, channel 0 of each RGB PNG; uint8 into "
                     "vspipe.process.run_tiles (normalizes /255 once) or float32 /255 into model directly",
            "output": "(N, 2, H, W) float32 in [0, 1] (sigmoid): channel 0 green neurons (anti-TuJ1), 1 blue nuclei (Hoechst)",
            "geometry": "vspipe.tiling tile 256 overlap 16 (224 core), reflected padding, H and W of tiles divisible by 4",
            "load": "from vspipe.model import load_checkpoint; model = load_checkpoint('model.pt', map_location='cpu')",
            "pipeline": "python -m vspipe.run --weights model.pt ... (same checkpoint format as save_checkpoint)",
        },
    }
    _write_json(out / "handoff.json", result)
    return result


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="post-training checks and handoff (training-split fields only)")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out-dir", type=Path, required=True)
    common.add_argument("--device", default="cpu")
    common.add_argument("--batch", type=int, default=16)
    common.add_argument("--tile", type=int, default=256)
    common.add_argument("--overlap", type=int, default=16)
    p = sub.add_parser("data-panel", parents=[common])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--field", default="train0")
    p = sub.add_parser("direct-vs-tiled", parents=[common])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--field", default="train19")
    p.add_argument("--size", type=int, default=1024)
    p = sub.add_parser("pipeline-png", parents=[common])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--field", default="train19")
    p.add_argument("--png", type=Path, required=True)
    p = sub.add_parser("handoff", parents=[common])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return {"data-panel": data_panel, "direct-vs-tiled": direct_vs_tiled, "pipeline-png": pipeline_png,
            "handoff": handoff}[args.command](args)


if __name__ == "__main__":
    main()
