"""Post-training checks and handoff on synthetic fixtures."""

import json

import numpy as np
import pytest

from tests.test_training_audit import build_dataset, run_args
from vspipe import checks
from vspipe import run as run_module
from vspipe import train as train_module


@pytest.fixture()
def trained(tmp_path):
    root = build_dataset(tmp_path / "ds", height=64, width=80)
    run_dir = tmp_path / "run"
    train_module.main(run_args(root, run_dir))
    return root, run_dir


GEOM = ["--tile", "32", "--overlap", "4", "--batch", "8"]


def test_checks_refuse_test_fields(trained, tmp_path):
    root, run_dir = trained
    for command in (["data-panel"], ["direct-vs-tiled", "--checkpoint", str(run_dir / "best.pt")]):
        with pytest.raises(ValueError, match="training-split fields only"):
            checks.main([*command, "--data", str(root), "--field", "test0", "--out-dir", str(tmp_path / "x"), *GEOM])


def test_data_panel(trained, tmp_path):
    root, _ = trained
    result = checks.main(["data-panel", "--data", str(root), "--field", "train0", "--out-dir", str(tmp_path / "p")])
    assert result["shape_input"] == [13, 64, 80] and (tmp_path / "p" / "train0_data_panel.png").exists()


def test_direct_vs_tiled_reports_differences(trained, tmp_path):
    root, run_dir = trained
    result = checks.main(["direct-vs-tiled", "--data", str(root), "--checkpoint", str(run_dir / "best.pt"),
                          "--field", "train3", "--size", "64", "--out-dir", str(tmp_path / "d"), *GEOM])
    assert result["crop_yx_size"][2] == 64 and np.isfinite(result["max_abs_diff"])
    assert np.load(tmp_path / "d" / "abs_diff.npy").shape == (2, 64, 64)


def test_pipeline_png_matches_float_prediction(trained, tmp_path):
    root, run_dir = trained
    run_module.main(["--data", str(root), "--fields", "train3", "--weights", str(run_dir / "best.pt"), "--trials", "1",
                     "--no-warmup", "--out", str(tmp_path / "raw"), "--images-dir", str(tmp_path / "img"),
                     "--experiment", "check", "--member", "somesh", *GEOM])
    png = tmp_path / "img" / "somesh" / "check" / "train3.png"
    result = checks.main(["pipeline-png", "--data", str(root), "--checkpoint", str(run_dir / "best.pt"),
                          "--field", "train3", "--png", str(png), "--out-dir", str(tmp_path / "pp"), *GEOM])
    assert result["passed"], result


def test_handoff_package_reloads_in_fresh_process(trained, tmp_path):
    _, run_dir = trained
    result = checks.main(["handoff", "--checkpoint", str(run_dir / "best.pt"), "--run-dir", str(run_dir),
                          "--out-dir", str(tmp_path / "h")])
    assert result["passed"] and result["sha256"] == json.loads((run_dir / "best.json").read_text())["sha256"]
    assert (tmp_path / "h" / "model.pt").exists() and (tmp_path / "h" / "data_manifest.json").exists()


def test_handoff_refuses_a_checkpoint_that_was_not_selected(trained, tmp_path):
    _, run_dir = trained
    other = tmp_path / "other.pt"
    other.write_bytes((run_dir / "best.pt").read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="not the validation-selected"):
        checks.main(["handoff", "--checkpoint", str(other), "--run-dir", str(run_dir), "--out-dir", str(tmp_path / "h")])
