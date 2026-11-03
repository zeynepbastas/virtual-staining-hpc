"""Frozen evaluation on synthetic fixtures (the synthetic test field is a software fixture, not real quality)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from skimage.metrics import structural_similarity

from tests.test_training_audit import build_dataset, run_args
from vspipe import frozen_eval
from vspipe import train as train_module
from vspipe.data import find_fields, load_fluorescence, normalize
from vspipe.metrics import ssim


@pytest.fixture()
def trained(tmp_path):
    root = build_dataset(tmp_path / "ds", height=64, width=80)
    run_dir = tmp_path / "run"
    train_module.main(run_args(root, run_dir))
    return root, run_dir


def evaluate(root, run_dir, *extra):
    return frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "test0", "--tile", "32",
                             "--overlap", "4", "--batch", "8", "--allow-partial-dataset", *extra])


def test_frozen_eval_writes_floats_rows_and_panels(trained):
    root, run_dir = trained
    summary = evaluate(root, run_dir, "--reference")
    out = run_dir / "frozen_eval"
    prediction = np.load(out / "pred_test0.npy")
    assert prediction.shape == (2, 64, 80) and prediction.dtype == np.float32  # original size, unquantized
    assert not np.array_equal(prediction, np.round(prediction * 255) / 255)
    rows = list(csv.DictReader(open(out / "quality_fields.csv")))
    assert [r["source"].split(":")[0] for r in rows] == ["checkpoint", "train_mean_baseline", "reference_isl"]
    assert all(r["field"] == "test0" and r["well"] == "r03c04" for r in rows)
    long_rows = list(csv.DictReader(open(out / "quality_long.csv")))
    assert len(long_rows) == 3 * 2 and {r["channel"] for r in long_rows} == {"green", "blue"}
    assert (out / "panels" / "test0_panel.png").stat().st_size > 0 and (out / "panels" / "test0_closeups.png").exists()
    assert summary["checkpoint_sha256"] == json.loads((run_dir / "best.json").read_text())["sha256"]
    assert summary["ssim_settings"]["win_size"] == 7 and summary["scikit_image"]
    model_summary = summary["sources"][f"checkpoint:{summary['checkpoint_sha256'][:12]}"]["summary"]
    assert {"mean_over_fields_mse_green", "pixel_pooled_mse_blue"} <= set(model_summary)
    assert summary["sources"]["reference_isl"]["kind"] == "reference"  # labelled, never ours


def test_score_matches_float_truth_recomputed_independently(trained):
    root, run_dir = trained
    summary = evaluate(root, run_dir)
    field = find_fields(root)["test0"]
    prediction = np.load(run_dir / "frozen_eval" / "pred_test0.npy")
    truth = normalize(load_fluorescence(field))
    expected = float(np.mean((prediction.astype(np.float64) - truth.astype(np.float64)) ** 2))
    got = summary["sources"][f"checkpoint:{summary['checkpoint_sha256'][:12]}"]["per_field"][0]["mse"]
    assert got == pytest.approx(expected, rel=1e-9)


def test_baseline_is_training_derived_constant(trained):
    root, run_dir = trained
    summary = evaluate(root, run_dir)
    fields = find_fields(root)
    manifest = json.loads((run_dir / "data_manifest.json").read_text())
    pixels = [normalize(load_fluorescence(fields[i])).astype(np.float64) for i in manifest["split"]["optimization"]]
    expected = sum(p.sum(axis=(1, 2)) for p in pixels) / sum(p.shape[1] * p.shape[2] for p in pixels)
    np.testing.assert_allclose(summary["baseline_channel_means_green_blue"], expected)


def test_second_evaluation_is_refused(trained):
    root, run_dir = trained
    evaluate(root, run_dir)
    with pytest.raises(FileExistsError, match="evaluated once"):
        evaluate(root, run_dir)


def test_changed_checkpoint_is_refused(trained):
    root, run_dir = trained
    copy = run_dir / "best.pt"
    copy.write_bytes(copy.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="differs from the checkpoint frozen"):
        evaluate(root, run_dir, "--checkpoint", str(copy))
    authoritative = Path(json.loads((run_dir / "best.json").read_text())["checkpoint"])
    authoritative.write_bytes(authoritative.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="differs from the checkpoint frozen"):
        evaluate(root, run_dir)
    assert not (run_dir / "frozen_eval").exists()


def test_unfinished_training_is_refused(trained):
    root, run_dir = trained
    (run_dir / "status.json").write_text(json.dumps({"state": "running", "epoch": 1}))
    with pytest.raises(RuntimeError, match="terminal state"):
        evaluate(root, run_dir)


def test_train_field_is_refused(trained):
    root, run_dir = trained
    with pytest.raises(ValueError, match="test fields only"):
        frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "train0",
                          "--allow-partial-dataset"])


def test_ssim_settings_match_the_installed_scikit_image_default():
    rng = np.random.default_rng(0)
    a, b = rng.random((60, 70)).astype(np.float32), rng.random((60, 70)).astype(np.float32)
    explicit = structural_similarity(b, a, data_range=1.0, win_size=7, gaussian_weights=False,
                                     use_sample_covariance=True, channel_axis=None)
    assert ssim(a, b) == pytest.approx(explicit, abs=1e-12)  # the shared default equals the frozen explicit settings


def test_moved_dataset_copy_is_accepted_by_hash(trained, tmp_path):
    import shutil

    root, run_dir = trained
    moved = tmp_path / "elsewhere" / "vs_dataset"
    shutil.copytree(root, moved)
    summary = evaluate(moved, run_dir)
    assert summary["baseline_channel_means_green_blue"]


def test_failed_attempt_leaves_no_out_dir_and_is_recorded_then_retry_works(trained, monkeypatch):
    root, run_dir = trained
    real = frozen_eval.predict_field

    def fail(*a, **k):
        raise MemoryError("simulated")

    monkeypatch.setattr(frozen_eval, "predict_field", fail)
    with pytest.raises(MemoryError):
        evaluate(root, run_dir)
    assert not (run_dir / "frozen_eval").exists()
    assert len(list(run_dir.glob("frozen_eval.partial-*"))) == 1  # kept as a record of the failed attempt
    monkeypatch.setattr(frozen_eval, "predict_field", real)
    evaluate(root, run_dir)
    assert (run_dir / "frozen_eval" / "summary.json").exists()
    assert len((run_dir / "frozen_eval_attempts.jsonl").read_text().splitlines()) == 2


def test_evaluation_is_once_per_run_whatever_the_out_dir(trained, tmp_path):
    root, run_dir = trained
    evaluate(root, run_dir)
    with pytest.raises(FileExistsError, match="already evaluated once"):
        evaluate(root, run_dir, "--out-dir", str(tmp_path / "another"))


def test_training_cannot_resume_after_a_test_evaluation(trained):
    root, run_dir = trained
    evaluate(root, run_dir)
    with pytest.raises(RuntimeError, match="already evaluated"):
        train_module.main(["--data", str(root), "--val-fields", "2", "--epochs", "5", "--crops-per-field", "4",
                           "--batch", "3", "--tile", "32", "--overlap", "4", "--base-width", "8", "--seed", "438",
                           "--resume", str(run_dir), "--allow-partial-dataset"])


def test_duplicate_fields_are_refused(trained):
    root, run_dir = trained
    with pytest.raises(ValueError, match="duplicate"):
        frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "test0", "test0",
                          "--allow-partial-dataset"])


def test_geometry_must_match_the_training_run(trained):
    root, run_dir = trained  # trained with tile 32 / overlap 4
    with pytest.raises(ValueError, match="geometry"):
        frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "test0", "--tile", "64",
                          "--overlap", "4", "--allow-partial-dataset"])
    summary = frozen_eval.main(["--data", str(root), "--run-dir", str(run_dir), "--fields", "test0",
                                "--allow-partial-dataset"])  # defaults come from the run
    assert (summary["tile"], summary["overlap"]) == (32, 4)
