"""Frozen test evaluation: score the validation-selected checkpoint on the three test fields, once.

Run only after training has finished and the checkpoint was chosen by validation alone. The
checkpoint's sha256 must equal the one the trainer froze in best.json, and the output
directory must be new, so the test fields are evaluated once per run. Nothing here tunes
anything from the test numbers.

    python -m vspipe.frozen_eval --data ../vs_dataset --run-dir RUN_DIR

What it writes to RUN_DIR/frozen_eval (all from unquantized float predictions):
    pred_<field>.npy             float32 (2, H, W) at the original size, green then blue
    quality_fields.csv           one row per field and source, the common QUALITY_COLUMNS
    quality_long.csv             derived six-row long form (field x channel)
    summary.json                 channel means across fields, pooled means, SSIM settings, hashes
    test_manifest.json           test file hashes (structure only; no scores)
    panels/<field>_*.png         brightfield, truth/prediction/error panels, seam and border close-ups

Sources compared, always labelled: the trained checkpoint, a constant per-channel mean of the
optimization fields' targets (a baseline, not a model) and, with --reference, the dataset's own
PREDICTED images (a different model, never ours).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import DEFAULT_DATA_DIR, find_fields, load_brightfield, load_fluorescence, load_reference_prediction, normalize
from .metrics import predict_field, score, write_quality_row
from .model import load_checkpoint
from .preflight import check_expected_mapping, run_preflight, sha256_bytes, sha256_file
from .train import FROZEN_EVAL_ATTEMPTS, acquire_run_lock

FROZEN_EVAL_RECORD = "frozen_eval_record.json"  # in the run directory once an evaluation has completed
from .process import resolve_device

SSIM_SETTINGS = {"win_size": 7, "gaussian_weights": False, "use_sample_covariance": True, "channel_axis": None,
                 "data_range": 1.0}
CHANNELS = ("green", "blue")


def train_mean_baseline(fields, manifest: dict) -> np.ndarray:
    """Per-channel mean over the optimization fields' targets (pixel pooled), shape (2,)."""
    frozen = {f["id"]: f for f in manifest["fields"]}
    total, count = np.zeros(2), 0
    for field in fields:
        rel = f"{field.split}/{field.fluorescence.name}"  # manifest keys are split/filename, whatever the data path
        if frozen[field.id]["files"][rel] != sha256_file(field.fluorescence):
            raise RuntimeError(f"{field.id}: target file differs from the frozen training manifest")
        target = normalize(load_fluorescence(field)).astype(np.float64)
        total += target.sum(axis=(1, 2))
        count += target.shape[1] * target.shape[2]
    return total / count


def _rows(source: str, field, result: dict) -> dict:
    return {"source": source, "field": field.id, "well": field.well,
            "timestamp": datetime.now().isoformat(timespec="seconds"), **{k: f"{v:.6f}" for k, v in result.items()}}


def make_panels(out_dir: Path, field, stack: np.ndarray, truth: np.ndarray, prediction: np.ndarray, overlap: int,
                tile_size: int, label: str) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    stride = tile_size - 2 * overlap
    paths = []
    height, width = truth.shape[1:]
    # one display scale per channel, shared by truth, prediction and error, so panels are comparable
    vmax = [max(float(np.percentile(truth[c], 99.9)), 1e-3) for c in range(2)]

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for c, name in enumerate(CHANNELS):
        error = np.abs(prediction[c] - truth[c])
        axes[c, 0].imshow(normalize(stack[6]), cmap="gray", vmin=0, vmax=1)
        axes[c, 0].set_title("brightfield z=6")
        axes[c, 1].imshow(truth[c], cmap="gray", vmin=0, vmax=vmax[c])
        axes[c, 1].set_title(f"true {name}")
        axes[c, 2].imshow(prediction[c], cmap="gray", vmin=0, vmax=vmax[c])
        axes[c, 2].set_title(f"predicted {name}")
        im = axes[c, 3].imshow(error, cmap="magma", vmin=0, vmax=vmax[c])
        axes[c, 3].set_title(f"|error| {name} (mean {error.mean():.4f})")
        fig.colorbar(im, ax=axes[c, 3], fraction=0.046)
        for ax in axes[c]:
            ax.axis("off")
    fig.suptitle(f"{field.id} ({field.well})  {label}\ngray scale 0..{vmax[0]:.3f} green, 0..{vmax[1]:.3f} blue (same for true, "
                 "predicted and error)", fontsize=10)
    fig.tight_layout()
    paths.append(out_dir / f"{field.id}_panel.png")
    fig.savefig(paths[-1], dpi=110)
    plt.close(fig)

    # close-ups: an interior tile-core boundary (where stitched centers meet) and the image's bottom-right corner
    half = 48

    def window(center_y: int, center_x: int) -> tuple[int, int]:
        """Top-left of a 2*half square around a point, kept inside the image."""
        return (int(np.clip(center_y - half, 0, max(height - 2 * half, 0))),
                int(np.clip(center_x - half, 0, max(width - 2 * half, 0))))

    spots = {"seam": window(stride, stride), "corner": window(height, width)}
    fig, axes = plt.subplots(4, 2, figsize=(9, 18))
    for col, (spot, (y0, x0)) in enumerate(spots.items()):
        ys, xs = slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half)
        for row, (name, c, arr) in enumerate([("true green", 0, truth), ("pred green", 0, prediction),
                                              ("true blue", 1, truth), ("pred blue", 1, prediction)]):
            axes[row, col].imshow(arr[c][ys, xs], cmap="gray", vmin=0, vmax=vmax[c])
            axes[row, col].set_title(f"{name}: {spot} at y{y0} x{x0}", fontsize=9)
            axes[row, col].axis("off")
            if spot == "seam":
                for edge_y in [stride - y0]:
                    if 0 <= edge_y < 2 * half:
                        axes[row, col].axhline(edge_y - 0.5, color="red", lw=0.5, alpha=0.6)
                for edge_x in [stride - x0]:
                    if 0 <= edge_x < 2 * half:
                        axes[row, col].axvline(edge_x - 0.5, color="red", lw=0.5, alpha=0.6)
    fig.suptitle(f"{field.id} ({field.well})  close-ups, red lines = stitched tile-core boundaries", fontsize=10)
    fig.tight_layout()
    paths.append(out_dir / f"{field.id}_closeups.png")
    fig.savefig(paths[-1], dpi=110)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="frozen evaluation of the validation-selected checkpoint on the test fields")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: the checkpoint named in RUN_DIR/best.json")
    parser.add_argument("--out-dir", type=Path, default=None, help="new directory; default RUN_DIR/frozen_eval")
    parser.add_argument("--fields", nargs="+", default=["test0", "test1", "test2"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tile", type=int, default=None, help="default and required: the run's validation geometry")
    parser.add_argument("--overlap", type=int, default=None, help="default and required: the run's validation geometry")
    parser.add_argument("--reference", action="store_true", help="also score the dataset's PREDICTED images, labelled separately")
    parser.add_argument("--no-panels", action="store_true")
    parser.add_argument("--allow-partial-dataset", action="store_true", help="synthetic fixtures only")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    frozen = json.loads((run_dir / "best.json").read_text())
    checkpoint = (args.checkpoint or Path(frozen["checkpoint"])).resolve()
    run_args = json.loads((run_dir / "run_manifest.json").read_text())["args"]
    trained_geometry = (int(run_args["tile"]), int(run_args["overlap"]))
    args.tile = trained_geometry[0] if args.tile is None else args.tile
    args.overlap = trained_geometry[1] if args.overlap is None else args.overlap
    if (args.tile, args.overlap) != trained_geometry:
        raise ValueError(f"tile/overlap {(args.tile, args.overlap)} differ from the geometry the checkpoint was "
                         f"validated with {trained_geometry}")
    out_dir = (args.out_dir or run_dir / "frozen_eval").resolve()
    if (run_dir / FROZEN_EVAL_RECORD).exists():
        done = json.loads((run_dir / FROZEN_EVAL_RECORD).read_text())
        raise FileExistsError(f"the test fields were already evaluated once for this run (results in {done['out_dir']})")
    if len(set(args.fields)) != len(args.fields):
        raise ValueError(f"duplicate fields in --fields {args.fields}")
    status = json.loads((run_dir / "status.json").read_text())
    if status["state"] not in ("completed", "early_stopped"):
        raise RuntimeError(f"training state is {status['state']!r}; evaluate only after training reached a terminal state")
    checkpoint_bytes = checkpoint.read_bytes()  # hash and load the very same bytes
    sha = sha256_bytes(checkpoint_bytes)
    if sha != frozen["sha256"]:
        raise RuntimeError(f"{checkpoint} sha256 {sha} differs from the checkpoint frozen at validation selection "
                           f"({frozen['sha256']})")
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; the test fields are evaluated once per run")
    data_dir = args.data.resolve()
    fields = find_fields(data_dir)
    if not args.allow_partial_dataset and (problems := check_expected_mapping(fields)):
        raise RuntimeError("; ".join(problems))
    selected = [fields[i] for i in args.fields]
    if any(f.split != "test" for f in selected):
        raise ValueError(f"frozen evaluation scores test fields only, got {[f.id for f in selected]}")
    train_manifest = json.loads((run_dir / "data_manifest.json").read_text())
    if train_manifest["data_dir"] != str(data_dir):
        print(f"note: training manifest data_dir {train_manifest['data_dir']} differs from {data_dir}; hashes are compared")

    # Everything is written to a fresh partial directory and renamed at the end, so a failed attempt never
    # leaves a half-filled out_dir. Every attempt is recorded in the run directory, and from the first
    # attempt on the trainer refuses to resume this run (no path from test numbers back to the checkpoint).
    lock = acquire_run_lock(run_dir)  # no training resume can run while the test fields are being scored
    try:
        started = datetime.now(timezone.utc)
        work_dir = out_dir.with_name(f"{out_dir.name}.partial-{started.strftime('%Y%m%dT%H%M%S%fZ')}")
        work_dir.mkdir(parents=True)
        attempts = run_dir / FROZEN_EVAL_ATTEMPTS
        previous = len(attempts.read_text().splitlines()) if attempts.exists() else 0
        if previous:
            print(f"note: {previous} earlier attempt(s) did not complete; see {attempts}")
        with open(attempts, "a") as handle:
            handle.write(json.dumps({"time": started.isoformat(timespec="seconds"), "checkpoint_sha256": sha,
                                     "fields": args.fields, "work_dir": str(work_dir), "out_dir": str(out_dir)}) + "\n")
        _, _, test_manifest = run_preflight(data_dir, args.fields, args.tile, not args.allow_partial_dataset)
        (work_dir / "test_manifest.json").write_text(json.dumps(test_manifest, indent=1, sort_keys=True))

        model = load_checkpoint(io.BytesIO(checkpoint_bytes), map_location="cpu")  # strict, weights_only, eval mode
        if model.config != frozen["config"]:
            raise RuntimeError(f"checkpoint config {model.config} differs from the frozen config {frozen['config']}")
        device = resolve_device(args.device)
        optimization = [fields[i] for i in train_manifest["split"]["optimization"]]
        baseline = train_mean_baseline(optimization, train_manifest)
        print(f"checkpoint {checkpoint} sha256 {sha}; baseline channel means (green, blue) = {baseline.round(5).tolist()}")

        sources = {f"checkpoint:{sha[:12]}": "model", "train_mean_baseline": "baseline"}
        if args.reference:
            sources["reference_isl"] = "reference"
        csv_path = work_dir / "quality_fields.csv"
        results: dict[str, list[dict]] = {name: [] for name in sources}
        panel_paths: list[str] = []
        for field in selected:
            stack = load_brightfield(field)
            truth = normalize(load_fluorescence(field))
            prediction = predict_field(field, model, device, args.batch, args.tile, args.overlap)  # float32, original H x W
            assert prediction.shape == truth.shape and prediction.dtype == np.float32
            np.save(work_dir / f"pred_{field.id}.npy", prediction)
            outputs = {f"checkpoint:{sha[:12]}": prediction,
                       "train_mean_baseline": np.broadcast_to(baseline.astype(np.float32)[:, None, None], truth.shape)}
            if args.reference:
                outputs["reference_isl"] = normalize(load_reference_prediction(field))
            for name, array in outputs.items():
                result = score(array, truth)
                write_quality_row(csv_path, {**_rows(name, field, result)})
                results[name].append({"field": field.id, "well": field.well, "n_pixels": int(truth.shape[1] * truth.shape[2]),
                                      **result})
                print(f"{name:28s} {field.id:6s} {field.well}  mse g {result['mse_green']:.5f} b {result['mse_blue']:.5f}  "
                      f"ssim g {result['ssim_green']:.4f} b {result['ssim_blue']:.4f}")
            if not args.no_panels:
                written = make_panels(work_dir / "panels", field, stack, truth, prediction, args.overlap, args.tile,
                                      f"checkpoint {sha[:12]}")
                panel_paths += [str(out_dir / "panels" / p.name) for p in written]  # final location after the rename

        with open(work_dir / "quality_long.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source", "field", "well", "channel", "mse", "ssim"])
            for name, rows in results.items():
                for r in rows:
                    for channel in CHANNELS:
                        writer.writerow([name, r["field"], r["well"], channel, f"{r['mse_' + channel]:.6f}",
                                         f"{r['ssim_' + channel]:.6f}"])

        def summarize(rows: list[dict]) -> dict:
            weights = np.array([r["n_pixels"] for r in rows], dtype=np.float64)
            out = {}
            for key in ("mse_green", "mse_blue", "ssim_green", "ssim_blue", "mse", "ssim"):
                values = np.array([r[key] for r in rows])
                out[f"mean_over_fields_{key}"] = float(values.mean())
                out[f"pixel_pooled_{key}"] = float((values * weights).sum() / weights.sum())
            return out

        import skimage

        summary = {
            "evaluated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha, "model_config": model.config,
            "training": {k: frozen[k] for k in ("epoch", "validation_mse_mean", "seed", "config_digest", "data_manifest_digest")},
            "test_manifest_digest": test_manifest["digest"], "fields": [{"id": f.id, "well": f.well} for f in selected],
            "tile": args.tile, "overlap": args.overlap, "device": str(device), "batch": args.batch,
            "prediction": "unquantized float32 from the validation-selected checkpoint through vspipe tile/run_tiles/untile",
            "ssim_settings": SSIM_SETTINGS, "scikit_image": skimage.__version__,
            "baseline_channel_means_green_blue": baseline.tolist(),
            "sources": {name: {"kind": sources[name], "per_field": results[name], "summary": summarize(results[name])}
                        for name in results},
            "panels": panel_paths,
            "notes": ["mean_over_fields weights each field equally; pixel_pooled weights by pixel count",
                      "three test fields only: no clinical accuracy claim",
                      "reference_isl, when present, is the dataset's own model and is not this project's result"],
        }
        (work_dir / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        if out_dir.exists():
            raise FileExistsError(f"{out_dir} appeared during the evaluation; results left in {work_dir}")
        # record first, then rename: a crash in between leaves the record (blocking a second evaluation)
        # pointing at the complete work_dir
        record = run_dir / f"{FROZEN_EVAL_RECORD}.tmp"
        record.write_text(json.dumps({"out_dir": str(out_dir), "work_dir_before_rename": str(work_dir),
                                      "checkpoint_sha256": sha, "fields": args.fields,
                                      "completed": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
        os.replace(record, run_dir / FROZEN_EVAL_RECORD)
        os.replace(work_dir, out_dir)
    finally:
        lock.close()
    print(f"frozen evaluation written to {out_dir}")
    return summary


if __name__ == "__main__":
    main()
