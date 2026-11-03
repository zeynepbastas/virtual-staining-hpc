import json

import numpy as np
import pytest

from tests.test_training_audit import build_dataset, run_args
from vspipe import correlation, frozen_eval
from vspipe import train as train_module


@pytest.fixture()
def trained(tmp_path):
    root = build_dataset(tmp_path / "ds", height=64, width=80)
    run_dir = tmp_path / "run"
    train_module.main(run_args(root, run_dir, "--epochs", "1"))
    return root, run_dir


def test_perfect_and_inverse_predictions(tmp_path):
    truth = np.random.default_rng(0).random((2, 40, 50)).astype(np.float32)
    same = correlation.correlations(truth * 0.5 + 0.1, truth, seed=1)
    flipped = correlation.correlations(1.0 - truth, truth, seed=1)
    assert same["pcc_green_all"] == pytest.approx(1.0) and same["pcc_blue_sampled"] == pytest.approx(1.0)
    assert flipped["pcc_green_all"] == pytest.approx(-1.0) and flipped["pcc_blue_sampled"] == pytest.approx(-1.0)


def test_constant_prediction_has_undefined_correlation():
    truth = np.random.default_rng(1).random((2, 30, 30)).astype(np.float32)
    result = correlation.correlations(np.full_like(truth, 0.25), truth, seed=1)
    assert all(result[k] is None for k in correlation.PCC_KEYS)  # null, never 0
    assert correlation.mean_or_null([0.5, None]) is None


def test_sample_is_capped_seeded_and_shared_by_channels():
    truth = np.random.default_rng(2).random((2, 40, 50)).astype(np.float32)
    prediction = truth + np.random.default_rng(3).normal(0, 0.1, truth.shape).astype(np.float32)
    a = correlation.correlations(prediction, truth, seed=7, sample=100)
    b = correlation.correlations(prediction, truth, seed=7, sample=100)
    assert a == b and a["n_sampled"] == 100
    assert correlation.correlations(prediction, truth, seed=7, sample=10**9)["n_sampled"] == 40 * 50


def test_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="shape mismatch"):
        correlation.correlations(np.zeros((2, 4, 4)), np.zeros((2, 4, 5)), seed=1)


def test_validation_mode_writes_report_for_validation_fields(trained, tmp_path):
    root, run_dir = trained
    best = json.loads((run_dir / "best.json").read_text())["checkpoint"]
    summary = correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--checkpoint", best,
                                "--fields", "train4", "--out-dir", str(tmp_path / "pcc_val")])
    assert summary["source"]["mode"] == "validation" and summary["fields"] == ["train4"]
    lines = (tmp_path / "pcc_val" / "pcc_fields.csv").read_text().splitlines()
    assert lines[0].startswith("field,well,pcc_green_sampled") and lines[1].startswith("train4,r03c09")


def test_validation_mode_refuses_test_fields(trained, tmp_path):
    root, run_dir = trained
    best = json.loads((run_dir / "best.json").read_text())["checkpoint"]
    with pytest.raises(ValueError, match="training-split"):
        correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--checkpoint", best,
                          "--fields", "test0", "--out-dir", str(tmp_path / "x")])


def test_test_mode_needs_the_finished_frozen_evaluation(trained, tmp_path):
    root, run_dir = trained
    predictions = run_dir / "frozen_eval"
    with pytest.raises(RuntimeError, match="test look has not happened"):
        correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--predictions-dir", str(predictions),
                          "--fields", "test0", "--out-dir", str(tmp_path / "pcc_test")])
    frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "test0",
                      "--allow-partial-dataset", "--no-panels"])
    summary = correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--predictions-dir", str(predictions),
                                "--fields", "test0", "--out-dir", str(tmp_path / "pcc_test")])
    assert summary["source"]["mode"] == "test"
    with pytest.raises(FileExistsError):
        correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--predictions-dir", str(predictions),
                          "--fields", "test0", "--out-dir", str(tmp_path / "pcc_test")])


def test_test_mode_refuses_train_fields_and_other_prediction_dirs(trained, tmp_path):
    root, run_dir = trained
    frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "test0",
                      "--allow-partial-dataset", "--no-panels"])
    with pytest.raises(ValueError, match="test fields only"):
        correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--predictions-dir", str(run_dir / "frozen_eval"),
                          "--fields", "train4", "--out-dir", str(tmp_path / "a")])
    with pytest.raises(ValueError, match="not the frozen evaluation"):
        correlation.main(["--data", str(root), "--run-dir", str(run_dir), "--predictions-dir", str(tmp_path),
                          "--fields", "test0", "--out-dir", str(tmp_path / "b")])
