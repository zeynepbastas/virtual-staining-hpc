"""Find fields in the dataset, parse the filenames, and read and write images.

The dataset is the DeepTrackAI copy of part of the In Silico Labeling data:
https://github.com/DeepTrackAI/vs_dataset

Filenames are one long comma separated list of key-value pairs, for example:

    lab-Rubin,condition-scott_1_0,acquisition_date,year-2016,month-2,day-6,well-r03c04,
    z_depth-0,channel,value-BRIGHTFIELD,is_mask-false,kind,value-ORIGINAL.png

Each field of view is one well and has 15 files:

    13 brightfield planes      z_depth-0 ... z_depth-12, channel BRIGHTFIELD, kind ORIGINAL
     1 fluorescence image      depth_computation MAXPROJECT, is_mask-false, kind ORIGINAL (ground truth)
     1 reference prediction    depth_computation MAXPROJECT, statistic MEDIAN, kind PREDICTED
                               (made by the original Google model; only a baseline for us)

All files are 8-bit RGB PNGs. The brightfield files have three identical channels, so we
read only one. In the fluorescence files the red channel is empty, green is the neuron
stain (anti-TuJ1) and blue is the nucleus stain (Hoechst), so the model predicts two channels.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

N_PLANES = 13
SPLITS = ("test", "train")
DEFAULT_DATA_DIR = Path(os.environ.get("VS_DATA", "../vs_dataset"))

# Order of the two output channels everywhere in this project.
GREEN, BLUE = 0, 1


@dataclass(frozen=True)
class FileMeta:
    """What one filename tells us."""

    split: str  # "train" or "test"
    well: str  # for example "r03c04"
    date: str  # "2016-02-06"
    kind: str  # "brightfield", "fluorescence" or "prediction"
    z: int | None  # plane index for brightfield files, otherwise None
    path: Path


@dataclass
class Field:
    """One field of view (one well) with all of its files."""

    id: str  # "test0", "train7", ... (assigned by find_fields)
    split: str
    well: str
    brightfield: list[Path]  # 13 paths sorted by z
    fluorescence: Path
    prediction: Path | None


def parse_filename(path: str | Path) -> FileMeta:
    """Turn one dataset filename into a FileMeta. Raises ValueError for anything unexpected."""
    path = Path(path)
    split = path.parent.name
    tokens = path.stem.split(",")

    # Tokens are either "key-value" or a bare label ("channel", "kind", ...) whose value
    # follows in the next token as "value-X". We flatten both forms into one dict.
    meta: dict[str, str] = {}
    label: str | None = None
    for token in tokens:
        if "-" in token:
            key, value = token.split("-", 1)
            if key == "value" and label is not None:
                meta[label] = value
                label = None
            else:
                meta[key] = value
        else:
            label = token

    try:
        well = meta["well"]
        date = f"{int(meta['year']):04d}-{int(meta['month']):02d}-{int(meta['day']):02d}"
    except KeyError as exc:
        raise ValueError(f"cannot parse well or date from {path.name}") from exc

    if "z_depth" in meta and meta.get("channel") == "BRIGHTFIELD":
        return FileMeta(split, well, date, "brightfield", int(meta["z_depth"]), path)
    if meta.get("kind") == "PREDICTED":
        return FileMeta(split, well, date, "prediction", None, path)
    if meta.get("depth_computation") == "MAXPROJECT" and meta.get("kind") == "ORIGINAL":
        return FileMeta(split, well, date, "fluorescence", None, path)
    raise ValueError(f"unknown file kind: {path.name}")


def find_fields(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, Field]:
    """Scan train/ and test/ and return {field_id: Field}.

    Ids are "test0", "test1", ... and "train0", "train1", ..., assigned in sorted well order
    within each split. The ids are only stable for a full clone of the dataset, so do not
    mix results from partial checkouts. Run `python -m vspipe.data --list` to print the map.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"dataset directory not found: {data_dir} (clone https://github.com/DeepTrackAI/vs_dataset "
            "next to this repo, or pass --data / set VS_DATA)"
        )

    grouped: dict[tuple[str, str], list[FileMeta]] = {}
    for split in SPLITS:
        for path in sorted((data_dir / split).glob("*.png")):
            meta = parse_filename(path)
            grouped.setdefault((split, meta.well), []).append(meta)

    fields: dict[str, Field] = {}
    for split in SPLITS:
        wells = sorted(well for (s, well) in grouped if s == split)
        for index, well in enumerate(wells):
            files = grouped[(split, well)]
            planes = sorted((m for m in files if m.kind == "brightfield"), key=lambda m: m.z)
            zs = [m.z for m in planes]
            if zs != list(range(N_PLANES)):
                raise ValueError(f"field {split}/{well}: expected z planes 0..{N_PLANES - 1}, found {zs}")
            fluorescence = [m for m in files if m.kind == "fluorescence"]
            if len(fluorescence) != 1:
                raise ValueError(f"field {split}/{well}: expected 1 fluorescence file, found {len(fluorescence)}")
            prediction = [m for m in files if m.kind == "prediction"]
            field_id = f"{split}{index}"
            fields[field_id] = Field(
                id=field_id,
                split=split,
                well=well,
                brightfield=[m.path for m in planes],
                fluorescence=fluorescence[0].path,
                prediction=prediction[0].path if prediction else None,
            )
    if not fields:
        raise FileNotFoundError(f"no PNG files found under {data_dir}/train or {data_dir}/test")
    return fields


def select_fields(fields: dict[str, Field], ids: list[str]) -> list[Field]:
    """Pick fields by id and fail loudly on a typo."""
    missing = [i for i in ids if i not in fields]
    if missing:
        raise KeyError(f"unknown field ids {missing}; available: {sorted(fields)}")
    return [fields[i] for i in ids]


def read_channel(path: str | Path, channel: int = 0) -> np.ndarray:
    """Read one channel of an RGB PNG as a (H, W) uint8 array."""
    with Image.open(path) as image:
        return np.asarray(image)[..., channel].copy()


def load_brightfield(field: Field) -> np.ndarray:
    """Read the 13 brightfield planes of a field as a (13, H, W) uint8 array (z order)."""
    planes = [read_channel(p, 0) for p in field.brightfield]
    shapes = {p.shape for p in planes}
    if len(shapes) != 1:
        raise ValueError(f"field {field.id} ({field.well}): planes have different sizes {shapes}")
    return np.stack(planes, axis=0)


def load_two_channel(path: str | Path) -> np.ndarray:
    """Read green and blue of an RGB PNG as a (2, H, W) uint8 array (green first)."""
    with Image.open(path) as image:
        rgb = np.asarray(image)
    return np.stack([rgb[..., 1], rgb[..., 2]], axis=0).copy()


def load_fluorescence(field: Field) -> np.ndarray:
    """Ground truth fluorescence as (2, H, W) uint8: [green neurons, blue nuclei]."""
    return load_two_channel(field.fluorescence)


def load_reference_prediction(field: Field) -> np.ndarray:
    """The dataset's own predicted fluorescence as (2, H, W) uint8 (baseline only)."""
    if field.prediction is None:
        raise FileNotFoundError(f"field {field.id} ({field.well}) has no reference prediction file")
    return load_two_channel(field.prediction)


def normalize(stack: np.ndarray) -> np.ndarray:
    """uint8 image data to float32 in [0, 1]. Used identically for training and inference."""
    return stack.astype(np.float32) / 255.0


def to_rgb_uint8(two_channel: np.ndarray) -> np.ndarray:
    """(2, H, W) float in [0, 1] to (H, W, 3) uint8 with an empty red channel, like the dataset."""
    clipped = np.clip(two_channel, 0.0, 1.0)
    rgb = np.zeros((clipped.shape[1], clipped.shape[2], 3), dtype=np.uint8)
    rgb[..., 1] = np.round(clipped[GREEN] * 255.0).astype(np.uint8)
    rgb[..., 2] = np.round(clipped[BLUE] * 255.0).astype(np.uint8)
    return rgb


def save_prediction(two_channel: np.ndarray, path: str | Path) -> None:
    """Write a predicted (2, H, W) float image as an RGB PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_rgb_uint8(two_channel)).save(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="list the fields of the dataset and their ids")
    parser.add_argument("--data", default=DEFAULT_DATA_DIR, type=Path)
    parser.add_argument("--list", action="store_true", help="print the id to well mapping")
    args = parser.parse_args(argv)
    fields = find_fields(args.data)
    for field_id, field in fields.items():
        print(f"{field_id:8s} {field.split:5s} {field.well}  planes={len(field.brightfield)}  "
              f"prediction={'yes' if field.prediction else 'no'}")


if __name__ == "__main__":
    main()
