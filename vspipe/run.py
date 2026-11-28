"""Command line entry point: run the pipeline on some fields and record one CSV row per trial.

Pipeline stages for one field, each timed separately:

    read         load the 13 brightfield PNGs                       t_read
    tile         cut the (13, H, W) stack into overlapping tiles    t_tile
    process      model forward pass (+ h2d / d2h copies on a GPU)   t_process, t_h2d, t_d2h
    reassemble   stitch tile centers back into a (2, H, W) image    t_reassemble
    write        save the prediction as a PNG                       t_write
    total        wall clock from the start of read to the end of write

Everyone runs this same program with different flags (see README). Example:

    python -m vspipe.run --data ../vs_dataset --fields test0 \\
        --device cpu --batch 32 --workers 1 --threads 4 --trials 5 \\
        --experiment cpu_threads_batch --member zeynep

Before the timed trials there is one untimed warm-up pass over the first field, so worker
startup, library initialization and file cache effects do not land in trial 1. All
reported trials are therefore warm-cache runs; pass --no-warmup to see cold behavior.
"""

from __future__ import annotations

import argparse
import csv
import os
import socket
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .data import DEFAULT_DATA_DIR, Field, find_fields, load_brightfield, save_prediction, select_fields
from .model import DEFAULT_BASE_WIDTH, DEFAULT_DEPTH, count_parameters, get_model
from .parallel import TilePool
from .process import resolve_device, run_tiles, set_threads, warm_up
from .tiling import tile, tile_grid, untile

CSV_COLUMNS = [
    "member", "experiment", "field", "device", "workers", "threads", "batch_size", "tile_size",
    "overlap", "n_tiles", "weights", "trial", "t_read", "t_tile", "t_process", "t_h2d", "t_d2h",
    "t_reassemble", "t_write", "t_total", "tiles_per_s", "git_commit", "slurm_job_id", "node",
    "timestamp",
]

REPO_ROOT = Path(__file__).resolve().parent.parent


def git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Short commit hash. Uses git if available, else reads .git directly (the container has no git)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return read_git_head(repo_root)


def read_git_head(repo_root: Path) -> str:
    """Resolve .git/HEAD without the git binary: detached hash, loose ref, or packed-refs."""
    git_dir = Path(repo_root) / ".git"
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head[:7]
        ref = head[len("ref: "):]
        loose = git_dir / ref
        if loose.is_file():
            return loose.read_text().strip()[:7]
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0][:7]
    except OSError:
        pass
    return ""


def slurm_job_id() -> str:
    return os.environ.get("SLURM_JOB_ID", "")


def output_csv_path(out_dir: Path) -> Path:
    """One file per Slurm job (several configs in a job append to it), or one per local run."""
    job = slurm_job_id()
    name = f"{job}.csv" if job else f"local_{datetime.now():%Y%m%d-%H%M%S}.csv"
    return out_dir / name


def write_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})


def max_tiles_per_field(fields: list[Field], tile_size: int, overlap: int) -> int:
    """Largest tile count among the fields, from the PNG headers (no pixels are read)."""
    from PIL import Image

    counts = []
    for field in fields:
        with Image.open(field.brightfield[0]) as image:
            width, height = image.size
        rows, cols = tile_grid(height, width, tile_size, overlap)
        counts.append(rows * cols)
    return max(counts)


def warmup_batch_size(fields: list[Field], args: argparse.Namespace) -> int:
    """A batch never holds more tiles than one field has (108 at 256/16), so neither does warm-up.

    Without this cap, --batch 512 warmed up with 512 tiles at once and ran out of memory on an
    11 GB GPU although the timed runs never use more than one field's worth of tiles.
    """
    return max(1, min(args.batch, max_tiles_per_field(fields, args.tile, args.overlap)))


def process_field(
    field: Field,
    args: argparse.Namespace,
    device,
    model,
    pool: TilePool | None,
    image_path: Path | None,
) -> dict:
    """Run every stage on one field and return the timings as a dict (not yet a CSV row)."""
    t0 = time.perf_counter()
    stack = load_brightfield(field)  # (13, H, W) uint8
    t1 = time.perf_counter()
    tiles, coords = tile(stack, args.tile, args.overlap)
    t2 = time.perf_counter()
    if pool is None:
        preds, timings = run_tiles(model, tiles, device, args.batch)
    else:
        preds, timings = pool.run(tiles, args.batch)
    t3 = time.perf_counter()
    prediction = untile(preds, coords, stack.shape[1], stack.shape[2], args.overlap)  # (2, H, W) float32
    t4 = time.perf_counter()
    if image_path is not None:
        save_prediction(prediction, image_path)
    t5 = time.perf_counter()
    t_write = (t5 - t4) if image_path is not None else 0.0

    return {
        "field": field.id,
        "n_tiles": len(tiles),
        "t_read": t1 - t0,
        "t_tile": t2 - t1,
        "t_process": timings.t_process,
        "t_h2d": timings.t_h2d,
        "t_d2h": timings.t_d2h,
        "t_reassemble": t4 - t3,
        "t_write": t_write,
        "t_total": t5 - t0,
        "tiles_per_s": len(tiles) / timings.t_process if timings.t_process > 0 else 0.0,
        "height": stack.shape[1],
        "width": stack.shape[2],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="tiled virtual staining inference benchmark")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="path to the vs_dataset clone")
    parser.add_argument("--fields", nargs="+", default=["test0"], help="field ids, e.g. test0 test1 train3")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--batch", type=int, default=32, help="tiles per forward pass")
    parser.add_argument("--workers", type=int, default=1, help="worker processes (cpu only); 1 = no pool")
    parser.add_argument("--threads", type=int, default=1, help="torch threads per process")
    parser.add_argument("--tile", type=int, default=256, help="tile size in pixels")
    parser.add_argument("--overlap", type=int, default=16, help="overlap on each side in pixels")
    parser.add_argument("--weights", default="random", help="'random' or a checkpoint path")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random weights")
    parser.add_argument("--base-width", type=int, default=DEFAULT_BASE_WIDTH, help="U-Net width (random weights only)")
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help="U-Net depth (random weights only)")
    parser.add_argument("--trials", type=int, default=5, help="timed repetitions of the whole field list")
    parser.add_argument("--warmup-batches", type=int, default=3, help="untimed model batches per process before timing")
    parser.add_argument("--no-warmup", action="store_true", help="skip all warm-up (cold start, cold file cache)")
    parser.add_argument("--out", type=Path, default=None, help="CSV directory (default results/raw/<member>/)")
    parser.add_argument("--images-dir", type=Path, default=REPO_ROOT / "results" / "images", help="where predicted PNGs go")
    parser.add_argument("--no-write", action="store_true", help="skip writing predicted PNGs (t_write = 0)")
    parser.add_argument("--experiment", default="smoke", help="label for this experiment")
    parser.add_argument("--member", default=os.environ.get("USER", "unknown"), help="who is running this")
    args = parser.parse_args(argv)

    if args.workers > 1 and args.device != "cpu":
        parser.error("--workers > 1 is a cpu experiment; use --device cpu")
    if args.out is None:
        args.out = REPO_ROOT / "results" / "raw" / args.member
    return args


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    fields = select_fields(find_fields(args.data), args.fields)
    device = resolve_device(args.device)
    model_config = {"base_width": args.base_width, "depth": args.depth}

    print(f"vspipe {__version__}  commit={git_commit() or 'n/a'}  node={socket.gethostname()}  "
          f"slurm_job={slurm_job_id() or 'none'}")
    print("fields: " + ", ".join(f"{f.id}={f.split}/{f.well}" for f in fields))
    print(f"device={args.device} workers={args.workers} threads={args.threads} batch={args.batch} "
          f"tile={args.tile} overlap={args.overlap} weights={args.weights} trials={args.trials}")

    warmup_batches = 0 if args.no_warmup else args.warmup_batches
    pool: TilePool | None = None
    model = None
    if args.workers > 1:
        pool = TilePool(args.workers, args.weights, args.seed, args.threads, model_config,
                        args.batch, args.tile, warmup_batches)
    else:
        set_threads(args.threads)
        model = get_model(args.weights, args.seed, **model_config)
        print(f"model: {count_parameters(model):,} parameters, config {model.config}")

    def image_path_for(field: Field) -> Path | None:
        if args.no_write:
            return None
        return args.images_dir / args.member / args.experiment / f"{field.id}.png"

    csv_path = output_csv_path(args.out)
    rows_per_field: dict[str, list[dict]] = {f.id: [] for f in fields}
    try:
        if not args.no_warmup:
            # One untimed pass: spawn the workers or warm the model, and touch the first
            # field's files so the file cache state is the same for every timed trial.
            print("warm-up pass (not recorded) ...")
            if pool is not None:
                pool.start()
            else:
                warm_up(model, device, warmup_batch_size(fields, args), args.tile, warmup_batches)
            process_field(fields[0], args, device, model, pool, image_path_for(fields[0]))

        for trial in range(1, args.trials + 1):
            for field in fields:
                result = process_field(field, args, device, model, pool, image_path_for(field))
                row = {
                    "member": args.member,
                    "experiment": args.experiment,
                    "device": args.device,
                    "workers": args.workers,
                    "threads": args.threads,
                    "batch_size": args.batch,
                    "tile_size": args.tile,
                    "overlap": args.overlap,
                    "weights": args.weights,
                    "trial": trial,
                    "git_commit": git_commit(),
                    "slurm_job_id": slurm_job_id(),
                    "node": socket.gethostname(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    **{k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in result.items()},
                }
                write_row(csv_path, row)
                rows_per_field[field.id].append(result)
                print(f"trial {trial} {field.id} ({result['height']}x{result['width']}, {result['n_tiles']} tiles): "
                      f"read={result['t_read']:.3f} tile={result['t_tile']:.3f} process={result['t_process']:.3f} "
                      f"h2d={result['t_h2d']:.3f} d2h={result['t_d2h']:.3f} reassemble={result['t_reassemble']:.3f} "
                      f"write={result['t_write']:.3f} total={result['t_total']:.3f} s  "
                      f"({result['tiles_per_s']:.1f} tiles/s)")
    finally:
        if pool is not None:
            pool.close()

    print("medians over trials:")
    for field_id, results in rows_per_field.items():
        if results:
            total = statistics.median(r["t_total"] for r in results)
            rate = statistics.median(r["tiles_per_s"] for r in results)
            print(f"  {field_id}: total={total:.3f} s  process={statistics.median(r['t_process'] for r in results):.3f} s  "
                  f"{rate:.1f} tiles/s")
    print(f"rows written to {csv_path}")
    return csv_path


if __name__ == "__main__":
    main()
