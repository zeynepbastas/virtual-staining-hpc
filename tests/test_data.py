from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vspipe.data import (
    N_PLANES,
    find_fields,
    load_brightfield,
    load_fluorescence,
    normalize,
    parse_filename,
    save_prediction,
    to_rgb_uint8,
)

PREFIX = "lab-Rubin,condition-scott_1_0,acquisition_date,year-2016,month-2,day-6,well-"
BRIGHTFIELD = PREFIX + "{well},z_depth-{z},channel,value-BRIGHTFIELD,is_mask-false,kind,value-ORIGINAL.png"
FLUORESCENCE = PREFIX + "{well},depth_computation,value-MAXPROJECT,is_mask-false,kind,value-ORIGINAL.png"
PREDICTION = PREFIX + "{well},depth_computation,value-MAXPROJECT,statistic,value-MEDIAN,kind,value-PREDICTED.png"


def test_parse_real_filenames():
    bf = parse_filename(Path("test") / BRIGHTFIELD.format(well="r03c04", z=10))
    assert (bf.split, bf.well, bf.date, bf.kind, bf.z) == ("test", "r03c04", "2016-02-06", "brightfield", 10)

    fl = parse_filename(Path("train") / FLUORESCENCE.format(well="r02c05"))
    assert (fl.split, fl.well, fl.kind, fl.z) == ("train", "r02c05", "fluorescence", None)

    pr = parse_filename(Path("test") / PREDICTION.format(well="r03c07"))
    assert (pr.kind, pr.z) == ("prediction", None)


def test_unknown_filename_is_rejected():
    with pytest.raises(ValueError):
        parse_filename("test/lab-Rubin,well-r03c04,year-2016,month-2,day-6,kind,value-SOMETHING.png")


def make_field(root: Path, split: str, well: str, height: int = 40, width: int = 60, planes=range(N_PLANES)) -> None:
    rng = np.random.default_rng(abs(hash(well)) % 1000)
    (root / split).mkdir(parents=True, exist_ok=True)
    for z in planes:
        gray = rng.integers(0, 256, (height, width), dtype=np.uint8)
        Image.fromarray(np.stack([gray] * 3, axis=-1)).save(root / split / BRIGHTFIELD.format(well=well, z=z))
    rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    rgb[..., 0] = 0
    Image.fromarray(rgb).save(root / split / FLUORESCENCE.format(well=well))
    Image.fromarray(rgb).save(root / split / PREDICTION.format(well=well))


def test_find_fields_assigns_sorted_ids(tmp_path):
    for well in ["r03c07", "r03c04"]:
        make_field(tmp_path, "test", well)
    for well in ["r07c07", "r02c05", "r04c04"]:
        make_field(tmp_path, "train", well)
    fields = find_fields(tmp_path)
    assert list(fields) == ["test0", "test1", "train0", "train1", "train2"]
    assert fields["test0"].well == "r03c04"
    assert fields["train2"].well == "r07c07"
    assert len(fields["test0"].brightfield) == N_PLANES
    assert fields["test0"].prediction is not None


def test_missing_plane_fails_with_well_name(tmp_path):
    make_field(tmp_path, "test", "r03c04", planes=[z for z in range(N_PLANES) if z != 5])
    with pytest.raises(ValueError, match="r03c04"):
        find_fields(tmp_path)


def test_load_and_normalize(tmp_path):
    make_field(tmp_path, "test", "r03c04", height=40, width=60)
    field = find_fields(tmp_path)["test0"]
    stack = load_brightfield(field)
    assert stack.shape == (N_PLANES, 40, 60) and stack.dtype == np.uint8
    truth = load_fluorescence(field)
    assert truth.shape == (2, 40, 60)
    unit = normalize(stack)
    assert unit.dtype == np.float32 and unit.max() <= 1.0 and unit.min() >= 0.0


def test_save_prediction_round_trip(tmp_path):
    pred = np.random.default_rng(2).random((2, 20, 30), dtype=np.float32)
    path = tmp_path / "out" / "pred.png"
    save_prediction(pred, path)
    rgb = np.asarray(Image.open(path))
    assert rgb.shape == (20, 30, 3)
    assert rgb[..., 0].max() == 0
    assert np.array_equal(rgb, to_rgb_uint8(pred))
