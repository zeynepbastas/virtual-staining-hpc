"""Pearson correlation between predicted and true fluorescence, as in Christiansen et al. 2018.

The paper reports Pearson r per label, computed with scipy.stats.pearsonr over one million
randomly chosen pixel locations. This module does the same for our float predictions, per
field and channel, and also gives the correlation over all pixels. A constant prediction has
zero variance, so its r is undefined; it is recorded as null, not 0.

Validation fields can be scored at any time after training, from the checkpoint:

    python -m vspipe.correlation --data ../vs_dataset --run-dir RUN \
        --checkpoint RUN/best_epoch017.pt --fields train19 train20 train21 --out-dir RUN/pcc_validation

Test fields are only scored after the run's frozen evaluation has finished, from the predictions
that evaluation saved, so no new inference touches the test data:

    python -m vspipe.correlation --data ../vs_dataset --run-dir RUN \
        --predictions-dir RUN/frozen_eval --fields test0 test1 test2 --out-dir RUN/pcc_test

Tile size, overlap and seed come from the run's manifest, so the geometry matches training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from .data import DEFAULT_DATA_DIR, find_fields, load_fluorescence, normalize
from .frozen_eval import FROZEN_EVAL_RECORD
from .metrics import predict_field
from .model import load_checkpoint
from .process import resolve_device

PAPER_SAMPLE = 1_000_000
CHANNELS = ("green", "blue")
PCC_KEYS = [f"pcc_{c}_{kind}" for kind in ("sampled", "all") for c in CHANNELS]
COLUMNS = ["field", "well", *PCC_KEYS, "n_sampled", "seed", "timestamp"]


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson r of two 1-D arrays, or None when either one has no variance."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(pearsonr(x, y).statistic)


def correlations(prediction: np.ndarray, truth: np.ndarray, seed: int, sample: int = PAPER_SAMPLE) -> dict:
    """Per channel, r over the same random pixel locations for both arrays, and r over all pixels."""
    if prediction.shape != truth.shape:
        raise ValueError(f"shape mismatch: prediction {prediction.shape}, truth {truth.shape}")
    rng = np.random.default_rng(seed)
    n_pixels = truth.shape[1] * truth.shape[2]
    picked = np.sort(rng.choice(n_pixels, size=min(sample, n_pixels), replace=False))
    row = {}
    for c, name in enumerate(CHANNELS):
        p = prediction[c].reshape(-1).astype(np.float64)
        t = truth[c].reshape(-1).astype(np.float64)
        row[f"pcc_{name}_sampled"] = pearson(p[picked], t[picked])
        row[f"pcc_{name}_all"] = pearson(p, t)
    row["n_sampled"] = len(picked)
    row["seed"] = seed
    return row


def mean_or_null(values: list) -> float | None:
    """Mean over fields. If any field is undefined the mean is undefined too, so it is null."""
    if any(v is None for v in values):
        return None
    return float(np.mean(values))


def _cell(value) -> str:
    return "null" if value is None else (f"{value:.6f}" if isinstance(value, float) else str(value))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Pearson correlation of predictions with true fluorescence")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--fields", nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="score training-split fields with this checkpoint")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                        help="score test fields from the predictions saved by vspipe.frozen_eval")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args(argv)

    if (args.checkpoint is None) == (args.predictions_dir is None):
        raise ValueError("give exactly one of --checkpoint (validation fields) or --predictions-dir (test fields)")
    if len(set(args.fields)) != len(args.fields):
        raise ValueError(f"duplicate fields in {args.fields}")
    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; write each correlation report to a new directory")

    run_settings = json.loads((run_dir / "run_manifest.json").read_text())["args"]
    tile, overlap, seed = int(run_settings["tile"]), int(run_settings["overlap"]), int(run_settings["seed"])
    fields = find_fields(args.data.resolve())
    selected = [fields[i] for i in args.fields]

    if args.checkpoint is not None:
        if any(f.split != "train" for f in selected):
            raise ValueError("checkpoint mode scores training-split (validation) fields only; "
                             "test fields need --predictions-dir after the frozen evaluation")
        checkpoint_bytes = args.checkpoint.read_bytes()
        source = {"mode": "validation", "checkpoint": str(args.checkpoint.resolve()),
                  "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest()}
        model = load_checkpoint(io.BytesIO(checkpoint_bytes), map_location="cpu")
        device = resolve_device(args.device)
    else:
        if any(f.split != "test" for f in selected):
            raise ValueError("predictions mode scores test fields only")
        record_path = run_dir / FROZEN_EVAL_RECORD
        if not record_path.exists():
            raise RuntimeError("the test look has not happened for this run yet; the frozen evaluation must finish first")
        record = json.loads(record_path.read_text())
        if Path(record["out_dir"]).resolve() != args.predictions_dir.resolve():
            raise ValueError(f"predictions dir {args.predictions_dir} is not the frozen evaluation of this run")
        source = {"mode": "test", "predictions_dir": str(args.predictions_dir.resolve()),
                  "frozen_eval_checkpoint_sha256": record["checkpoint_sha256"]}

    rows = []
    for field in selected:
        truth = normalize(load_fluorescence(field))
        if args.checkpoint is not None:
            prediction = predict_field(field, model, device, args.batch, tile, overlap)
        else:
            prediction = np.load(args.predictions_dir / f"pred_{field.id}.npy")
        result = correlations(prediction, truth, seed)
        rows.append({"field": field.id, "well": field.well, **result,
                     "timestamp": datetime.now().isoformat(timespec="seconds")})
        print(f"{field.id:8s} {field.well}  " + "  ".join(
            f"{k} {_cell(result[k])}" for k in PCC_KEYS))

    summary = {
        "source": source, "tile": tile, "overlap": overlap, "seed": seed,
        "sample_size_per_field": PAPER_SAMPLE,
        "reference": "Christiansen et al. 2018, Cell 173:792, Pearson r via scipy.stats.pearsonr on 1,000,000 random pixels",
        "fields": [r["field"] for r in rows],
        "mean_over_fields": {k: mean_or_null([r[k] for r in rows]) for k in PCC_KEYS},
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    out_dir.mkdir(parents=True)
    with open(out_dir / "pcc_fields.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow([_cell(r[c]) if c in r else "" for c in COLUMNS])
    (out_dir / "pcc_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["mean_over_fields"], indent=1))
    print(f"written to {out_dir}")
    return summary


if __name__ == "__main__":
    main()
