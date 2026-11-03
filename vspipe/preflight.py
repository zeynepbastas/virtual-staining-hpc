"""Independent data preflight and frozen manifest for training (Somesh's trainer).

`vspipe.data` assumes several properties of the PNGs (RGB, equal sizes, duplicated brightfield
channels, one fluorescence file per well, one acquisition per well). This module checks them
for every file instead of assuming them, hashes every file it reads and freezes the field
identities, so a partial or different dataset copy can never silently shift the aliases
(train0, test1, ...) that the rest of the project relies on.

Nothing here writes inside the dataset directory, and nothing here looks at test quality: for
test fields only file structure is checked, never a score.

    python -m vspipe.preflight --data ../vs_dataset --out manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .data import DEFAULT_DATA_DIR, N_PLANES, Field, find_fields, parse_filename

# README: test0..test2 are these wells; train0..train21 are the 22 training wells (sorted).
EXPECTED_TEST_WELLS = ["r03c04", "r03c06", "r03c07"]
EXPECTED_TRAIN_WELLS = [
    "r02c05", "r02c06", "r02c09", "r03c08", "r03c09", "r04c04", "r04c05", "r04c06", "r04c07",
    "r04c08", "r05c04", "r05c07", "r05c09", "r06c04", "r06c05", "r06c06", "r06c07", "r06c09",
    "r07c04", "r07c05", "r07c06", "r07c07",
]
FILES_PER_FIELD = N_PLANES + 2  # 13 brightfield + fluorescence + reference prediction
EXPECTED_PNG_COUNT = 25 * FILES_PER_FIELD  # 375


class PreflightError(RuntimeError):
    """The dataset breaks a contract the trainer relies on. The message lists every problem."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def filename_identity(path: str | Path) -> dict[str, str]:
    """lab, condition, acquisition date and well from the filename (vspipe.data drops lab/condition)."""
    meta: dict[str, str] = {}
    label: str | None = None
    for token in Path(path).stem.split(","):
        if "-" in token:
            key, value = token.split("-", 1)
            if key == "value" and label is not None:
                meta[label] = value
                label = None
            else:
                meta[key] = value
        else:
            label = token
    return {
        "lab": meta.get("lab", ""),
        "condition": meta.get("condition", ""),
        "date": f"{meta.get('year', '?')}-{meta.get('month', '?')}-{meta.get('day', '?')}",
        "well": meta.get("well", ""),
    }


def _read_png(path: Path) -> tuple[str, np.ndarray | None, str, str | None]:
    """(sha256, array or None, PIL mode, decode error). Reads the file once for hash and pixels."""
    data = path.read_bytes()
    digest = sha256_bytes(data)
    try:
        with Image.open(io.BytesIO(data)) as image:
            mode = image.mode
            return digest, np.asarray(image).copy(), mode, None
    except Exception as exc:  # corrupt or truncated PNG: report with the file name, do not crash
        return digest, None, "?", f"{type(exc).__name__}: {exc}"


def _channel_stats(array: np.ndarray) -> dict[str, float]:
    return {"min": int(array.min()), "max": int(array.max()), "mean": float(array.mean(dtype=np.float64))}


def preflight_field(field: Field, data_dir: Path, min_size: int = 0) -> dict:
    """Validate and hash all files of one field. Returns a report; `errors` empty means it passed."""
    errors: list[str] = []
    warnings: list[str] = []
    files: dict[str, str] = {}
    identities: set[tuple[str, str, str, str]] = set()
    sizes: dict[str, tuple[int, int]] = {}

    paths = list(field.brightfield) + [field.fluorescence] + ([field.prediction] if field.prediction else [])
    if field.prediction is None:
        errors.append(f"{field.id} ({field.well}): no reference prediction file (expected {FILES_PER_FIELD} files)")

    # numeric z order: planes must be exactly z_depth 0..12 in that order
    zs = [parse_filename(p).z for p in field.brightfield]
    if zs != list(range(N_PLANES)):
        errors.append(f"{field.id} ({field.well}): brightfield z order {zs} is not 0..{N_PLANES - 1}")
    if len(set(field.brightfield)) != N_PLANES:
        errors.append(f"{field.id} ({field.well}): duplicate brightfield planes")
    if parse_filename(field.fluorescence).kind != "fluorescence":
        errors.append(f"{field.id} ({field.well}): target {field.fluorescence.name} is not ORIGINAL MAXPROJECT fluorescence")

    plane_stats: list[dict] = []
    fluor_stats: dict | None = None
    for path in paths:
        rel = str(path.relative_to(data_dir))
        digest, array, mode, error = _read_png(path)
        files[rel] = digest
        ident = filename_identity(path)
        identities.add((ident["lab"], ident["condition"], ident["date"], ident["well"]))
        if error is not None:
            errors.append(f"{rel}: cannot decode ({error})")
            continue
        if mode != "RGB" or array.ndim != 3 or array.shape[2] != 3:
            errors.append(f"{rel}: expected RGB, got mode {mode} with shape {array.shape}")
            continue
        if array.dtype != np.uint8:
            errors.append(f"{rel}: expected uint8, got {array.dtype}")
            continue
        sizes[rel] = (int(array.shape[0]), int(array.shape[1]))
        kind = parse_filename(path).kind
        if kind == "brightfield":
            if not (np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 0], array[..., 2])):
                errors.append(f"{rel}: brightfield RGB channels are not identical (the loader reads channel 0 only)")
            plane_stats.append(_channel_stats(array[..., 0]))
        elif kind == "fluorescence":
            fluor_stats = {name: _channel_stats(array[..., i]) for i, name in enumerate(["red", "green", "blue"])}
            if fluor_stats["red"]["max"] != 0:
                warnings.append(f"{rel}: red fluorescence channel is not empty (max {fluor_stats['red']['max']}); "
                                "reported, not discarded; the loader ignores it")

    if len(identities) > 1:
        errors.append(f"{field.id} ({field.well}): conflicting acquisition identities within one well: {sorted(identities)}")
    if {w for *_, w in identities} - {field.well}:
        errors.append(f"{field.id} ({field.well}): files from another well: {sorted(identities)}")
    if len(set(sizes.values())) > 1:
        errors.append(f"{field.id} ({field.well}): files disagree on (height, width): "
                      f"{sorted(set(sizes.values()))}")
    height, width = next(iter(sizes.values())) if sizes else (0, 0)
    if min_size and sizes and (height < min_size or width < min_size):
        errors.append(f"{field.id} ({field.well}): {height}x{width} is smaller than the {min_size} px crop")

    identity = sorted(identities)[0] if identities else ("", "", "", "")
    return {
        "id": field.id,
        "split": field.split,
        "well": field.well,
        "lab": identity[0],
        "condition": identity[1],
        "date": identity[2],
        "height": height,
        "width": width,
        "n_files": len(files),
        "files": files,
        "brightfield_stats": plane_stats,
        "fluorescence_stats": fluor_stats,
        "errors": errors,
        "warnings": warnings,
    }


def preflight_fields(fields: list[Field], data_dir: Path, min_size: int = 0, workers: int = 4) -> list[dict]:
    """Preflight several fields; decode work runs in threads (PIL releases the GIL)."""
    data_dir = Path(data_dir)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda f: preflight_field(f, data_dir, min_size), fields))


def check_expected_mapping(fields: dict[str, Field]) -> list[str]:
    """Compare the discovered id->well map with the README's. Different means a different or partial copy."""
    problems = []
    expected = {f"test{i}": w for i, w in enumerate(EXPECTED_TEST_WELLS)}
    expected.update({f"train{i}": w for i, w in enumerate(EXPECTED_TRAIN_WELLS)})
    found = {i: f.well for i, f in fields.items()}
    if found != expected:
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        changed = sorted(i for i in expected if i in found and found[i] != expected[i])
        problems.append(f"field/well mapping differs from the README: missing ids {missing}, unexpected ids {extra}, "
                        f"changed {[(i, expected[i], found[i]) for i in changed]}")
    return problems


def count_pngs(data_dir: Path) -> int:
    return sum(len(list((Path(data_dir) / split).glob("*.png"))) for split in ("train", "test"))


def manifest_digest(manifest: dict) -> str:
    """Stable hash of the frozen identities: ids, splits, wells and every file hash."""
    core = [
        {"id": f["id"], "split": f["split"], "well": f["well"], "files": f["files"]}
        for f in sorted(manifest["fields"], key=lambda f: (f["split"], f["id"]))
    ]
    return sha256_bytes(json.dumps(core, sort_keys=True).encode())


def build_manifest(data_dir: Path, fields: list[Field], reports: list[dict], dataset_commit: str | None = None) -> dict:
    manifest = {
        "data_dir": str(Path(data_dir).resolve()),
        "dataset_commit": dataset_commit,
        "fields": [{k: v for k, v in r.items() if k not in ("errors", "warnings")} for r in reports],
        "warnings": [w for r in reports for w in r["warnings"]],
    }
    manifest["digest"] = manifest_digest(manifest)
    return manifest


def verify_manifest(manifest: dict, reports: list[dict]) -> list[str]:
    """Compare a previously frozen manifest with fresh reports for the fields that were re-read."""
    frozen = {f["id"]: f for f in manifest["fields"]}
    problems = []
    for report in reports:
        old = frozen.get(report["id"])
        if old is None:
            problems.append(f"{report['id']} is not in the frozen manifest")
        elif (old["well"], old["files"]) != (report["well"], report["files"]):
            problems.append(f"{report['id']} ({report['well']}) differs from the frozen manifest (well or file hashes)")
    return problems


def run_preflight(
    data_dir: Path,
    ids: list[str] | None = None,
    min_size: int = 0,
    require_full_dataset: bool = True,
    dataset_commit: str | None = None,
) -> tuple[dict[str, Field], list[dict], dict]:
    """Discover, validate and hash. Raises PreflightError listing every problem found."""
    data_dir = Path(data_dir)
    problems: list[str] = []
    try:
        fields = find_fields(data_dir)
    except (ValueError, FileNotFoundError) as exc:
        raise PreflightError(f"cannot discover fields in {data_dir}: {exc}") from exc
    if require_full_dataset:
        problems += check_expected_mapping(fields)
        n_png = count_pngs(data_dir)
        if n_png != EXPECTED_PNG_COUNT:
            problems.append(f"expected {EXPECTED_PNG_COUNT} PNG files, found {n_png}")
    selected = [fields[i] for i in (ids if ids is not None else fields)]
    reports = preflight_fields(selected, data_dir, min_size)
    for report in reports:
        problems += report["errors"]
    if problems:
        raise PreflightError("data preflight failed:\n  " + "\n  ".join(problems))
    return fields, reports, build_manifest(data_dir, selected, reports, dataset_commit)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="validate and hash the dataset; write a frozen manifest")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=None, help="manifest JSON to write (refuses to overwrite)")
    parser.add_argument("--min-size", type=int, default=256, help="smallest allowed height/width (the crop size)")
    parser.add_argument("--allow-partial-dataset", action="store_true",
                        help="skip the README id/well mapping and 375-file checks (synthetic fixtures only)")
    parser.add_argument("--dataset-commit", default=None, help="commit of the dataset copy, recorded in the manifest")
    args = parser.parse_args(argv)

    data_dir = args.data.resolve()
    print(f"dataset: {data_dir}")
    fields, reports, manifest = run_preflight(
        data_dir, None, args.min_size, not args.allow_partial_dataset, args.dataset_commit
    )
    for r in reports:
        planes, fl = r["brightfield_stats"], r["fluorescence_stats"]
        print(f"{r['id']:8s} {r['split']:5s} {r['well']}  {r['height']}x{r['width']}  files={r['n_files']}  "
              f"brightfield min {min(p['min'] for p in planes)} max {max(p['max'] for p in planes)} "
              f"mean {np.mean([p['mean'] for p in planes]):.2f} | "
              + "  ".join(f"{c} min {fl[c]['min']} max {fl[c]['max']} mean {fl[c]['mean']:.2f}" for c in ("red", "green", "blue")))
    for warning in manifest["warnings"]:
        print("WARNING", warning)
    print(f"all {len(reports)} fields passed; manifest digest {manifest['digest']}")
    if args.out is not None:
        if args.out.exists():
            raise FileExistsError(f"{args.out} exists; refusing to overwrite a frozen manifest")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        print(f"manifest written to {args.out}")


if __name__ == "__main__":
    main()
