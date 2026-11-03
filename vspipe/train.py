"""Training script: makes a checkpoint that the pipeline can load, with an auditable run record.

Somesh owns the real training; this file is the contract, in runnable form:

  * uses the SAME modules as inference (`data.normalize`, `model.UNet`, `tiling`), so the
    checkpoint loads in `vspipe.run` and `vspipe.metrics` without any mismatch
  * trains only on `train*` fields; the 3 `test*` fields are never read (asserted in code)
  * the validation split comes out of the training fields (default: the last 3)
  * saves with `model.save_checkpoint`, which stores the architecture config in the file

Training data are random tile-sized crops from the training fields, with random flips.
Each epoch draws a fixed number of crops per field. Crops are decoded lazily from a bounded
cache of whole fields, so memory does not grow with the number of crops or epochs.

Every run writes to its own directory (never overwritten):

    best.pt / best.json     best checkpoint by validation MSE (atomic) and its sha256/provenance
    resume.pt               last epoch state for --resume (separate file, not a checkpoint)
    log.jsonl               one JSON row per epoch (missing measurements are null, never 0)
    data_manifest.json      split, field ids -> wells, sha256 of every file read
    run_manifest.json       code/data/environment/Slurm record
    status.json             running / completed / early_stopped / failed

    python -m vspipe.train --data ../vs_dataset --epochs 20 --out checkpoints/model.pt
    python -m vspipe.train --data ../vs_dataset --dry-run          # checks only, writes nothing
    python -m vspipe.train --data ../vs_dataset --resume RUN_DIR   # continue a compatible run
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel

from .data import DEFAULT_DATA_DIR, Field, find_fields, load_brightfield, load_fluorescence, normalize
from .metrics import score
from .model import DEFAULT_BASE_WIDTH, DEFAULT_DEPTH, UNet, count_parameters, save_checkpoint
from .preflight import run_preflight, sha256_file, verify_manifest

FROZEN_EVAL_ATTEMPTS = "frozen_eval_attempts.jsonl"  # written by vspipe.frozen_eval; blocks further training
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
            crop_x, crop_y = paired_crop(stack, target, y, x, size, bool(rng.random() < 0.5), bool(rng.random() < 0.5))
            xs.append(crop_x)
            ys.append(crop_y)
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


def paired_crop(stack: np.ndarray, target: np.ndarray, y: int, x: int, size: int,
                flip_x: bool, flip_y: bool, rot90: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One crop of input and target at identical coordinates, flips and quarter turns (uint8)."""
    crop_x = stack[:, y : y + size, x : x + size]
    crop_y = target[:, y : y + size, x : x + size]
    if flip_x:
        crop_x, crop_y = crop_x[:, :, ::-1], crop_y[:, :, ::-1]
    if flip_y:
        crop_x, crop_y = crop_x[:, ::-1, :], crop_y[:, ::-1, :]
    if rot90 % 4:
        crop_x, crop_y = np.rot90(crop_x, rot90, axes=(1, 2)), np.rot90(crop_y, rot90, axes=(1, 2))
    return np.ascontiguousarray(crop_x), np.ascontiguousarray(crop_y)


class FieldCache:
    """Decoded whole fields, at most `capacity` at a time (least recently used is dropped)."""

    def __init__(self, capacity: int, expected_sha256: dict[Path, str] | None = None) -> None:
        self.capacity = max(1, capacity)
        self._items: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.loads = 0
        self.expected_sha256 = expected_sha256  # absolute path -> sha256 from the frozen manifest

    def get(self, field: Field) -> tuple[np.ndarray, np.ndarray]:
        if field.id in self._items:
            self._items.move_to_end(field.id)
            return self._items[field.id]
        pair = load_verified(field, self.expected_sha256)
        self.loads += 1
        self._items[field.id] = pair
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return pair


def load_verified(field: Field, expected_sha256: dict[Path, str] | None) -> tuple[np.ndarray, np.ndarray]:
    """(13, H, W) input and (2, H, W) target as uint8; with hashes given, the files must still match them."""
    pair = (load_brightfield(field), load_fluorescence(field))
    if expected_sha256 is not None:
        for path in [*field.brightfield, field.fluorescence]:
            if sha256_file(path) != expected_sha256[Path(path).resolve()]:
                raise RuntimeError(f"{path} changed since the data manifest was frozen; stopping")
    return pair


def plan_epoch(fields: list[Field], sizes: dict[str, tuple[int, int]], crops_per_field: int, size: int,
               cache_fields: int, rng: np.random.Generator,
               rot90: bool = False) -> list[list[tuple[Field, int, int, bool, bool, int]]]:
    """Draw every crop of one epoch up front (cheap, no pixels) as groups of at most `cache_fields` fields.

    Crops are shuffled inside a group, so each field is decoded about once per epoch while the
    cache stays bounded. Each crop comes from a single field. With rot90, each crop also gets a random
    quarter turn (drawn only then, so runs without rot90 consume the generator exactly as before).
    """
    order = rng.permutation(len(fields))
    groups = []
    for start in range(0, len(order), cache_fields):
        specs = []
        for index in order[start : start + cache_fields]:
            field = fields[int(index)]
            height, width = sizes[field.id]
            for _ in range(crops_per_field):
                y = int(rng.integers(0, height - size + 1))
                x = int(rng.integers(0, width - size + 1))
                flips = (bool(rng.random() < 0.5), bool(rng.random() < 0.5))
                specs.append((field, y, x, *flips, int(rng.integers(0, 4)) if rot90 else 0))
        groups.append([specs[i] for i in rng.permutation(len(specs))])
    return groups


def make_ema_update(decay: float):
    """EMA update for AveragedModel with the usual warm-up: decay_t = min(decay, (1 + t) / (10 + t)).

    Without the warm-up the first (random) weights keep a decay**t share for thousands of steps.
    Integer buffers (BatchNorm num_batches_tracked) are copied, not averaged.
    """

    def update(ema_list, current_list, num_averaged):
        if torch.is_floating_point(ema_list[0]):
            t = float(num_averaged)
            torch._foreach_lerp_(ema_list, current_list, 1.0 - min(decay, (1.0 + t) / (10.0 + t)))
        else:
            for ema_tensor, current in zip(ema_list, current_list):
                ema_tensor.copy_(current)

    return update


def epoch_batches(fields, sizes, crops_per_field, size, batch, cache_fields, cache: FieldCache, rng, rot90=False):
    """Yield (x, y) float32 batches in [0, 1]. Normalization happens here, exactly once."""
    for group in plan_epoch(fields, sizes, crops_per_field, size, cache_fields, rng, rot90):
        for start in range(0, len(group), batch):
            xs, ys = [], []
            for field, y, x, flip_x, flip_y, quarter_turns in group[start : start + batch]:
                stack, target = cache.get(field)
                crop_x, crop_y = paired_crop(stack, target, y, x, size, flip_x, flip_y, quarter_turns)
                xs.append(crop_x)
                ys.append(crop_y)
            yield normalize(np.stack(xs)), normalize(np.stack(ys))


def evaluate_fields(model: UNet, data, device, size: int, overlap: int, batch: int) -> list[dict]:
    """Per-field scores. `data` is [(Field, uint8 stack, uint8 target)]; whole fields, original pixels."""
    rows = []
    for field, stack, target in data:
        tiles, coords = tile(stack, size, overlap)
        preds, _ = run_tiles(model, tiles, device, batch)  # uint8 tiles in; run_tiles normalizes once
        prediction = untile(preds, coords, stack.shape[1], stack.shape[2], overlap)
        result = score(prediction, normalize(target))
        rows.append({"field": field.id, "well": field.well, "n_pixels": int(stack.shape[1] * stack.shape[2]), **result})
    return rows


def aggregate_validation(rows: list[dict]) -> dict:
    """Mean over fields (the selection criterion) and, separately, pixel-pooled means."""
    weights = np.array([r["n_pixels"] for r in rows], dtype=np.float64)

    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    def pooled(key):
        return float(np.sum(weights * np.array([r[key] for r in rows])) / weights.sum())

    return {
        "validation_mse_green": mean("mse_green"),
        "validation_mse_blue": mean("mse_blue"),
        "validation_mse_mean": mean("mse"),
        "validation_ssim_green": mean("ssim_green"),
        "validation_ssim_blue": mean("ssim_blue"),
        "validation_pooled_mse_mean": pooled("mse"),
        "validation_pooled_ssim_mean": pooled("ssim"),
    }


def _replace_durably(tmp: Path, path: Path) -> None:
    """fsync the finished temporary file, then rename it over `path` (readers see old or new, never half)."""
    with open(tmp, "rb+") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    _replace_durably(tmp, path)


def atomic_save_checkpoint(model: UNet, path: Path) -> None:
    """save_checkpoint to a temporary file, then rename, so readers never see a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    save_checkpoint(model, tmp)
    _replace_durably(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    _replace_durably(tmp, path)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    _replace_durably(tmp, dst)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def environment_record() -> dict:
    import PIL
    import skimage

    status = _git("status", "--porcelain")
    sources = sorted((REPO_ROOT / "vspipe").glob("*.py"))
    return {
        "code_files_sha256": {p.name: sha256_file(p) for p in sources},
        "code_commit": _git("rev-parse", "HEAD"),
        "code_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "code_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scikit_image": skimage.__version__,
        "pillow": PIL.__version__,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_") and k in (
            "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE", "SLURM_JOB_NODELIST")},
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def peak_process_memory_bytes() -> int | None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024  # macOS reports bytes, Linux KiB


def config_digest(args, data_digest: str) -> str:
    """Hash of everything that must match to resume a run (epochs, patience and device may change).

    cache_fields is included because it groups the crop plan and so changes the sample order. The
    optional recipe flags enter only when used, so digests of runs without them are unchanged. With a
    cosine schedule the epoch count is fixed too (the schedule is planned over it).
    """
    core = {k: getattr(args, k) for k in ("seed", "lr", "batch", "tile", "overlap", "base_width", "depth",
                                          "crops_per_field", "val_fields", "cache_fields")}
    if args.lr_schedule != "constant":  # the schedule depends on the planned epoch count
        core.update(lr_schedule=args.lr_schedule, min_lr=args.min_lr, epochs=args.epochs)
    if args.rot90:
        core["rot90"] = True
    if args.loss != "mse":
        core["loss"] = args.loss
    if args.ema:
        core["ema"] = args.ema
    core["data_manifest_digest"] = data_digest
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="train the small U-Net on the training fields")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-fields", type=int, default=3, help="how many training fields to hold out (at least 1)")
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
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the best checkpoint here (refuses to overwrite an existing file)")
    # additions for the audited run
    parser.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better validation MSE")
    parser.add_argument("--cache-fields", type=int, default=6, help="whole fields kept decoded in memory at once")
    parser.add_argument("--run-dir", type=Path, default=None, help="new directory for this run's records")
    parser.add_argument("--resume", type=Path, default=None, help="run directory to continue (config and data must match)")
    parser.add_argument("--dry-run", action="store_true", help="validate data, split and arguments, check one crop, write nothing")
    parser.add_argument("--allow-partial-dataset", action="store_true",
                        help="skip the README id/well mapping and 375-file checks (synthetic test fixtures only)")
    parser.add_argument("--dataset-commit", default=None, help="commit of the dataset copy, recorded in the manifest")
    # optional training recipe (all off by default = the original behaviour)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                        help="cosine: anneal per epoch from --lr to --min-lr over --epochs")
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--loss", choices=["mse", "l1"], default="mse",
                        help="training loss; train MSE is logged either way and selection is always by validation MSE")
    parser.add_argument("--rot90", action="store_true", help="also random quarter turns (paired) in addition to flips")
    parser.add_argument("--ema", type=float, default=0.0,
                        help="validate and save an exponential moving average of the weights with this decay (0 = off)")
    return parser


def check_args(args, n_train_fields: int) -> None:
    """Reject values that would silently do the wrong thing."""
    problems = []
    for name in ("epochs", "crops_per_field", "batch", "tile", "patience", "cache_fields", "val_fields"):
        if getattr(args, name) < 1:
            problems.append(f"--{name.replace('_', '-')} must be at least 1, got {getattr(args, name)}")
    if not (args.lr > 0 and math.isfinite(args.lr)):
        problems.append(f"--lr must be positive and finite, got {args.lr}")
    if args.overlap < 0:
        problems.append(f"--overlap must not be negative, got {args.overlap}")
    if args.tile >= 1 and args.overlap >= 0 and args.tile <= 2 * args.overlap:
        problems.append(f"--tile {args.tile} must be larger than 2 * overlap ({2 * args.overlap})")
    if args.depth >= 1 and args.tile % 2**args.depth:
        problems.append(f"--tile {args.tile} must be divisible by {2 ** args.depth} for depth {args.depth}")
    if args.base_width < 1 or args.depth < 1:
        problems.append("--base-width and --depth must be at least 1")
    if not (0.0 <= args.min_lr < args.lr):
        problems.append(f"--min-lr must be in [0, lr), got {args.min_lr}")
    if not (0.0 <= args.ema < 1.0):
        problems.append(f"--ema must be in [0, 1), got {args.ema}")
    if args.val_fields >= 1 and args.val_fields >= n_train_fields:
        problems.append(f"--val-fields {args.val_fields} leaves no optimization fields ({n_train_fields} training fields)")
    if problems:
        raise ValueError("invalid arguments:\n  " + "\n  ".join(problems))


def split_fields(fields: dict[str, Field], val_fields: int) -> tuple[list[Field], list[Field]]:
    """Optimization and validation fields, both from the train split only (last N in find_fields order)."""
    train_all = [f for f in fields.values() if f.split == "train"]
    check_ok = val_fields >= 1 and val_fields < len(train_all)
    if not check_ok:
        raise ValueError(f"--val-fields must be at least 1 and less than {len(train_all)}, got {val_fields}")
    train, val = train_all[: len(train_all) - val_fields], train_all[len(train_all) - val_fields :]
    assert_no_test_fields(train + val)
    return train, val


def assert_no_test_fields(fields: list[Field]) -> None:
    """Rule 2: optimization, validation and checkpoint choice may only touch the train split."""
    leaked = [f.id for f in fields if f.split != "train" or f.id.startswith("test")]
    if leaked:
        raise AssertionError(f"test fields must never be used before the frozen evaluation: {leaked}")
    ids = [f.id for f in fields]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"duplicate fields in the split: {ids}")


def _jsonl_append(path: Path, row: dict) -> None:
    with open(path, "a") as handle:
        handle.write(json.dumps(row, sort_keys=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _truncate_log_after(path: Path, epoch: int) -> None:
    """Drop log rows past the resume epoch (a crash between the log write and the resume save)."""
    if not path.exists():
        return
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    kept = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:  # torn final append (crash or full disk): drop it
                print(f"note: dropping an unreadable last line of {path}")
                continue
            raise
        if row["epoch"] <= epoch:
            kept.append(line)
    atomic_write_text(path, "".join(line + "\n" for line in kept))


class Interrupted(BaseException):
    """Raised from the SIGTERM/SIGHUP handler (Slurm time limit, scancel, closed terminal) so the run is recorded."""


def _raise_interrupted(signum, frame):
    raise Interrupted(f"received signal {signum}")


def _require_finite(name: str, value: float, epoch: int) -> None:
    if not math.isfinite(value):
        raise FloatingPointError(f"{name} is {value} at epoch {epoch}; stopping without saving this epoch as best")


def acquire_run_lock(run_dir: Path):
    """Exclusive lock on the run directory for this process's lifetime (two writers would corrupt the records)."""
    handle = open(run_dir / ".lock", "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"{run_dir} is in use by another process (lock held); not starting a second writer") from None
    return handle


def main(argv: list[str] | None = None) -> Path | None:
    """Run with SIGTERM/SIGHUP turned into exceptions, restored only after every record is written."""
    previous = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            previous[sig] = signal.signal(sig, _raise_interrupted)
        except ValueError:  # not the main thread; keep the defaults
            pass
    try:
        return _main(argv)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _main(argv: list[str] | None = None) -> Path | None:
    invocation_start = time.perf_counter()
    parser = build_parser()
    argv_used = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    data_dir = args.data.resolve()
    print(f"dataset (resolved): {data_dir}")
    fields = find_fields(data_dir)
    print("field id -> well:", {i: f.well for i, f in fields.items()})
    train_all = [f for f in fields.values() if f.split == "train"]
    check_args(args, len(train_all))
    train_fields, val_fields = split_fields(fields, args.val_fields)
    print(f"training on {[f.id for f in train_fields]} ({len(train_fields)} fields), "
          f"validating on {[f.id for f in val_fields]}; test fields untouched")

    # independent preflight of every file the trainer will read (hashes every file)
    read_fields = train_fields + val_fields
    _, reports, manifest = run_preflight(
        data_dir, [f.id for f in read_fields], args.tile, not args.allow_partial_dataset, args.dataset_commit
    )
    for report in reports:
        planes = report["brightfield_stats"]
        fl = report["fluorescence_stats"]
        print(f"{report['id']:8s} {report['well']}  {report['height']}x{report['width']}  files={report['n_files']}  "
              f"input (13, {report['height']}, {report['width']}) uint8 min {min(p['min'] for p in planes)} "
              f"max {max(p['max'] for p in planes)} mean {np.mean([p['mean'] for p in planes]):.2f}; "
              f"target (2, {report['height']}, {report['width']}) green min {fl['green']['min']} max {fl['green']['max']} "
              f"mean {fl['green']['mean']:.2f}, blue min {fl['blue']['min']} max {fl['blue']['max']} mean {fl['blue']['mean']:.2f}")
        for z, stats in enumerate(planes):
            print(f"  brightfield z={z:2d} min {stats['min']:3d} max {stats['max']:3d} mean {stats['mean']:.2f}")
        for rel, digest in report["files"].items():
            print(f"  sha256 {digest}  {rel}")
    for warning in manifest["warnings"]:
        print("WARNING", warning)
    sizes = {r["id"]: (r["height"], r["width"]) for r in reports}
    manifest["split"] = {"optimization": [f.id for f in train_fields], "validation": [f.id for f in val_fields],
                         "test_untouched": [i for i, f in fields.items() if f.split == "test"]}
    data_digest = manifest["digest"]  # covers ids, splits, wells and every file hash (not the split key above)
    digest = config_digest(args, data_digest)
    crops_per_epoch = len(train_fields) * args.crops_per_field
    print(f"data manifest digest {data_digest}; config digest {digest}")
    print(f"plan: {args.epochs} epochs max x {crops_per_epoch} crops ({math.ceil(crops_per_epoch / args.batch)}+ steps), "
          f"batch {args.batch}, crop {args.tile}, lr {args.lr}, patience {args.patience}, seed {args.seed}, device {device}")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = UNet(base_width=args.base_width, depth=args.depth).to(device)
    print(f"model: {count_parameters(model):,} parameters, config {model.config}")

    if args.dry_run:
        stack, target = load_brightfield(train_fields[0]), load_fluorescence(train_fields[0])
        crop_x, crop_y = paired_crop(stack, target, 0, 0, args.tile, False, False)
        x, y = torch.from_numpy(normalize(crop_x[None])).to(device), torch.from_numpy(normalize(crop_y[None])).to(device)
        model.train()
        loss = nn.MSELoss()(model(x), y)
        loss.backward()
        if not math.isfinite(loss.item()):
            raise FloatingPointError("dry-run loss is not finite")
        print(f"dry run ok: crop {tuple(x.shape)} -> loss {loss.item():.5f}; nothing written")
        return None

    resuming = args.resume is not None
    run_dir = args.resume if resuming else (
        args.run_dir or (args.out.parent if args.out else REPO_ROOT / "runs") /
        f"{(args.out.stem + '_') if args.out else ''}{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_seed{args.seed}"
    )
    run_dir = Path(run_dir).resolve()
    out = args.out.resolve() if args.out is not None else None
    best_path, resume_path, log_path = run_dir / "best.pt", run_dir / "resume.pt", run_dir / "log.jsonl"
    best_ckpt: Path | None = None  # the authoritative best checkpoint (best_epochNNN.pt); best.pt and --out are copies
    best_sha: str | None = None
    if resuming:
        if args.run_dir is not None:
            raise ValueError("--run-dir cannot be combined with --resume (the run directory is the resume path)")
        if not resume_path.exists():
            raise FileNotFoundError(f"{resume_path} not found; nothing to resume")
        if (run_dir / FROZEN_EVAL_ATTEMPTS).exists():
            raise RuntimeError(f"the test fields were already evaluated for {run_dir}; training it further would let "
                               "test results influence the checkpoint. Start a new run instead")
        original_out = json.loads((run_dir / "run_manifest.json").read_text()).get("out")
        if (str(out) if out else None) != original_out:
            raise ValueError(f"this run copies its best checkpoint to --out {original_out}; resume with the same --out")
        frozen = json.loads((run_dir / "data_manifest.json").read_text())
        problems = verify_manifest(frozen, reports)
        if frozen["digest"] != data_digest:
            problems.append("data manifest digest differs from the frozen one")
        if problems:
            raise RuntimeError("cannot resume, data differs from the frozen manifest:\n  " + "\n  ".join(problems))
        if (run_dir / "best.json").exists():
            recorded = json.loads((run_dir / "best.json").read_text())
            best_ckpt, best_sha = Path(recorded["checkpoint"]), recorded["sha256"]
            if not best_ckpt.exists() or sha256_file(best_ckpt) != best_sha:
                raise RuntimeError(f"{best_ckpt} does not match the sha256 in best.json; the run's records are damaged")
            own = {sha256_file(p) for p in run_dir.glob("best_epoch*.pt")} | {best_sha}
            if out is not None and out.exists() and sha256_file(out) not in own:
                raise FileExistsError(f"{out} is not one of this run's checkpoints; refusing to overwrite it")
        lock = acquire_run_lock(run_dir)  # after the read-only refusals, so a refused resume never holds it
    else:
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} already exists; each run needs a new directory (use --resume to continue it)")
        if out is not None and out.exists():
            raise FileExistsError(f"{out} already exists; refusing to overwrite a checkpoint someone may be loading")
        run_dir.mkdir(parents=True)
        lock = acquire_run_lock(run_dir)
        atomic_write_text(run_dir / "data_manifest.json", json.dumps(manifest, indent=1, sort_keys=True))
        atomic_write_text(run_dir / "run_manifest.json", json.dumps({
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "argv": argv_used, "args": {k: str(v) for k, v in vars(args).items()},
            "out": str(out) if out else None,
            "config_digest": digest, "data_manifest_digest": data_digest,
            "environment": environment_record(),
        }, indent=1))
    _jsonl_append(run_dir / "invocations.jsonl", {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "resume": resuming, "argv": argv_used,
        "device": str(device), "environment": environment_record(),
    })
    print(f"run directory: {run_dir}")

    epoch = None
    status = "preparing"
    atomic_write_text(run_dir / "status.json", json.dumps({"state": status, "resume": resuming}))
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        # stepped after every epoch, so the last planned epoch trains exactly at --min-lr
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 1),
                                                                eta_min=args.min_lr)
                     if args.lr_schedule == "cosine" else None)
        # The EMA copy (BatchNorm buffers averaged too) is what gets validated and saved when --ema is on.
        ema = (AveragedModel(model, multi_avg_fn=make_ema_update(args.ema), use_buffers=True)
               if args.ema else None)
        selected = ema.module if ema is not None else model
        loss_fn = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()
        start_epoch, best_val, best_epoch, bad_epochs, samples_seen, step = 1, float("inf"), 0, 0, 0, 0
        replay_epoch = None
        if resuming:
            state = torch.load(resume_path, map_location=device, weights_only=True)
            if state["config_digest"] != digest:
                raise RuntimeError("cannot resume: config digest differs (seed, lr, batch, crop, overlap, model, "
                                   "crops per field, cache fields, validation split or data changed); start a new run")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler"])
            if ema is not None:
                ema.load_state_dict(state["ema"])
            rng.bit_generator.state = json.loads(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"].cpu())
            start_epoch, best_val, best_epoch = state["epoch"] + 1, state["best_val"], state["best_epoch"]
            bad_epochs, samples_seen, step = state["bad_epochs"], state["samples_seen"], state["step"]
            if best_ckpt is not None:
                recorded = json.loads((run_dir / "best.json").read_text())
                if recorded["epoch"] > state["epoch"]:
                    # best.json was written for an epoch whose resume state never got saved (crash in between).
                    # That epoch is re-run; matching its recorded value counts as the same improvement.
                    best_val, best_epoch, replay_epoch = recorded["validation_mse_mean"], recorded["epoch"], recorded["epoch"]
                for copy in [best_path] + ([out] if out else []):  # copies may lag after a crash: repair them
                    if not copy.exists() or sha256_file(copy) != best_sha:
                        atomic_copy(best_ckpt, copy)
                        print(f"note: refreshed {copy} from {best_ckpt}")
            _truncate_log_after(log_path, state["epoch"])
            print(f"resuming after epoch {state['epoch']} (best validation mse {best_val:.6f} at epoch {best_epoch})")

        expected = {(data_dir / rel).resolve(): sha for r in reports for rel, sha in r["files"].items()}
        val_data = [(f, *load_verified(f, expected)) for f in val_fields]
        cache = FieldCache(args.cache_fields, expected)
        run_start = time.perf_counter()
        preparation_seconds = run_start - invocation_start  # discovery, preflight hashing, validation field loading
        epoch = start_epoch - 1
        status = "early_stopped" if bad_epochs >= args.patience else "running"  # early_stopped: resumed a finished run
        atomic_write_text(run_dir / "status.json", json.dumps({"state": "running", "epoch": epoch}))

        for epoch in range(start_epoch, args.epochs + 1) if status == "running" else ():
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            sq_error_sum, n_elements, epoch_samples = 0.0, 0, 0
            loads_before = cache.loads
            epoch_lr = optimizer.param_groups[0]["lr"]
            for xb, yb in epoch_batches(train_fields, sizes, args.crops_per_field, args.tile, args.batch,
                                        args.cache_fields, cache, rng, args.rot90):
                x, y = torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)
                optimizer.zero_grad()
                prediction = model(x)
                loss = loss_fn(prediction, y)
                loss_value = loss.item()
                _require_finite("training loss", loss_value, epoch)
                if args.loss != "mse":  # keep logging train MSE so runs stay comparable
                    loss_value = nn.functional.mse_loss(prediction.detach(), y).item()
                loss.backward()
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                sq_error_sum += loss_value * y.numel()  # mean loss x elements = summed squared error
                n_elements += y.numel()
                epoch_samples += len(x)
                step += 1
            samples_seen += epoch_samples
            train_seconds = time.perf_counter() - t0
            train_mse = sq_error_sum / n_elements
            _require_finite("training mse", train_mse, epoch)

            if scheduler is not None:
                scheduler.step()
            selected.eval()
            val_rows = evaluate_fields(selected, val_data, device, args.tile, args.overlap, args.batch)
            val = aggregate_validation(val_rows)
            if ema is not None:  # the raw weights too, so the effect of the averaging is on record
                raw = aggregate_validation(evaluate_fields(model, val_data, device, args.tile, args.overlap, args.batch))
                val.update({"raw_validation_mse_mean": raw["validation_mse_mean"],
                            "raw_validation_mse_green": raw["validation_mse_green"],
                            "raw_validation_mse_blue": raw["validation_mse_blue"]})
            for key, value in val.items():
                _require_finite(key, value, epoch)

            value = val["validation_mse_mean"]
            if epoch == replay_epoch and value > best_val:
                # the re-run was not bit-identical; the crashed branch's checkpoint of this epoch stays the best
                improved, bad_epochs = False, 0
                print(f"note: replayed epoch {epoch} gave {value:.6f}, recorded best {best_val:.6f}; keeping the recorded one")
            elif value < best_val or epoch == replay_epoch:
                improved = True
                best_val, best_epoch, bad_epochs = value, epoch, 0
                best_ckpt = run_dir / f"best_epoch{epoch:03d}.pt"  # never overwritten by a later epoch
                atomic_save_checkpoint(selected, best_ckpt)
                best_sha = sha256_file(best_ckpt)
                atomic_write_text(run_dir / "best.json", json.dumps({
                    "checkpoint": str(best_ckpt), "sha256": best_sha, "copies": [str(best_path)] + ([str(out)] if out else []),
                    "config": selected.config, "weights": "ema" if ema is not None else "raw",
                    "seed": args.seed, "epoch": epoch, "validation_mse_mean": best_val,
                    "config_digest": digest, "data_manifest_digest": data_digest,
                }, indent=1))
                atomic_copy(best_ckpt, best_path)
                if out is not None:
                    atomic_copy(best_ckpt, out)
            else:
                improved = False
                bad_epochs += 1

            epoch_seconds = time.perf_counter() - t0
            _jsonl_append(log_path, {
                "run": run_dir.name, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "epoch": epoch, "step": step, "train_mse": train_mse, **val,
                "validation_fields": [{k: r[k] for k in ("field", "well", "mse_green", "mse_blue", "ssim_green", "ssim_blue")}
                                      for r in val_rows],
                "learning_rate": epoch_lr, "validated_weights": "ema" if ema is not None else "raw", "samples_seen": samples_seen, "batch_size": args.batch,
                "epoch_seconds": epoch_seconds, "train_seconds": train_seconds,
                "samples_per_second": epoch_samples / train_seconds if train_seconds > 0 else None,
                "field_loads": cache.loads - loads_before,
                "peak_process_memory": peak_process_memory_bytes(),
                "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                "improved": improved, "best_epoch": best_epoch,
                "checkpoint_path": str(best_ckpt) if best_ckpt else None, "checkpoint_sha256": best_sha,
            })
            atomic_torch_save({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                **({"scheduler": scheduler.state_dict()} if scheduler is not None else {}),
                **({"ema": ema.state_dict()} if ema is not None else {}),
                "best_val": best_val, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                "samples_seen": samples_seen, "step": step, "config_digest": digest,
                "data_manifest_digest": data_digest,
                "numpy_rng": json.dumps(rng.bit_generator.state), "torch_rng": torch.get_rng_state(),
            }, resume_path)
            atomic_write_text(run_dir / "status.json", json.dumps({"state": "running", "epoch": epoch}))
            print(f"epoch {epoch:3d}  train mse {train_mse:.5f}  val mse {val['validation_mse_mean']:.5f} "
                  f"(g {val['validation_mse_green']:.5f} b {val['validation_mse_blue']:.5f})  "
                  f"ssim g {val['validation_ssim_green']:.3f} b {val['validation_ssim_blue']:.3f}  "
                  f"({epoch_seconds:.1f} s){'  *best*' if improved else ''}", flush=True)
            if bad_epochs >= args.patience:
                status = "early_stopped"
                print(f"early stopping: no improvement for {args.patience} epochs")
                break
        if status == "running":
            status = "completed"
        atomic_write_text(run_dir / "status.json", json.dumps({
            "state": status, "epoch": epoch, "best_epoch": best_epoch, "best_validation_mse_mean": best_val,
            "best_checkpoint": str(best_ckpt) if best_ckpt else None, "best_sha256": best_sha,
            "best_copy": str(best_path) if best_ckpt else None,
            "preparation_seconds_this_invocation": preparation_seconds,
            "training_and_validation_seconds_this_invocation": time.perf_counter() - run_start,
        }, indent=1))
    except BaseException as exc:
        state = "interrupted" if isinstance(exc, (Interrupted, KeyboardInterrupt)) else "failed"
        atomic_write_text(run_dir / "status.json", json.dumps({"state": state, "epoch": epoch,
                                                               "error": f"{type(exc).__name__}: {exc}"}))
        raise
    finally:
        lock.close()
    print(f"{status}: best validation mse {best_val:.5f} at epoch {best_epoch}; checkpoint {best_ckpt} "
          f"(copy {out or best_path})")
    return out or best_path

if __name__ == "__main__":
    main()
