import json

import pytest

from tests.test_training_audit import build_dataset
from vspipe import gates


def test_gate_accepts_a_relative_out_dir(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    monkeypatch.chdir(tmp_path)
    gates.main(["--data", str(root), "--crop", "32", "--steps", "2", "--allow-partial-dataset",
                "--out-dir", "rel_gate"])
    assert (tmp_path / "rel_gate" / "fresh_process_output.npy").exists()


def test_gate_writes_evidence_and_refuses_test_fields_and_reuse(tmp_path):
    root = build_dataset(tmp_path / "ds")
    out = tmp_path / "gate"
    common = ["--data", str(root), "--crop", "32", "--steps", "5", "--allow-partial-dataset"]
    gates.main([*common, "--field", "train0", "--out-dir", str(out)])  # pass/fail is not asserted: noise targets
    result = json.loads((out / "one_crop_gate.json").read_text())
    assert result["steps"] == 5 and result["field"] == "train0" and result["fresh_process_max_abs_diff"] <= 1e-6
    assert result["gradients_finite_every_step"] and result["parameters_changed"]
    assert (out / "one_crop_curve.csv").exists() and (out / "gate_model.pt").exists()
    with pytest.raises(FileExistsError):
        gates.main([*common, "--out-dir", str(out)])
    with pytest.raises(ValueError, match="training data only"):
        gates.main([*common, "--field", "test0", "--out-dir", str(tmp_path / "g2")])
    with pytest.raises(ValueError, match="bounded"):
        gates.main([*common, "--steps", "201", "--out-dir", str(tmp_path / "g3")])
