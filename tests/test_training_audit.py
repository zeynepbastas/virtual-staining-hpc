"""Tests for the audited trainer, the data preflight and the model/checkpoint/metric gates.

All fixtures are synthetic software fixtures; nothing here reads the real dataset, and the
synthetic `test0` field exists only to prove that the trainer never touches it.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tests.test_data import BRIGHTFIELD, FLUORESCENCE, PREFIX, make_field
from vspipe import train as train_module
from vspipe.data import N_PLANES, find_fields, load_brightfield, normalize
from vspipe.metrics import score
from vspipe.model import UNet, load_checkpoint, save_checkpoint
from vspipe.preflight import (
    EXPECTED_TRAIN_WELLS,
    PreflightError,
    manifest_digest,
    preflight_field,
    run_preflight,
)
from vspipe.process import run_tiles
from vspipe.tiling import tile, untile
from vspipe.train import (
    FieldCache,
    assert_no_test_fields,
    check_args,
    build_parser,
    paired_crop,
    plan_epoch,
    split_fields,
)

TILE, OVERLAP = 32, 4


def build_dataset(root: Path, n_train: int = 5, height: int = 64, width: int = 80) -> Path:
    make_field(root, "test", "r03c04", height=height, width=width)
    for well in EXPECTED_TRAIN_WELLS[:n_train]:
        make_field(root, "train", well, height=height, width=width)
    return root


def run_args(data: Path, run_dir: Path, *extra: str) -> list[str]:
    return ["--data", str(data), "--val-fields", "2", "--epochs", "2", "--crops-per-field", "4", "--batch", "3",
            "--tile", str(TILE), "--overlap", str(OVERLAP), "--base-width", "8", "--seed", "438",
            "--run-dir", str(run_dir), "--allow-partial-dataset", *extra]


def read_log(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]


def test_preflight_accepts_good_field_and_orders_z_numerically(tmp_path):
    root = tmp_path / "ds"
    (root / "train").mkdir(parents=True)
    for z in range(N_PLANES):  # plane z is the constant z * 10, so order is visible in the pixels
        gray = np.full((40, 50), z * 10, dtype=np.uint8)
        Image.fromarray(np.stack([gray] * 3, -1)).save(root / "train" / BRIGHTFIELD.format(well="r02c05", z=z))
    rgb = np.zeros((40, 50, 3), dtype=np.uint8)
    rgb[..., 1:] = 5
    Image.fromarray(rgb).save(root / "train" / FLUORESCENCE.format(well="r02c05"))
    Image.fromarray(rgb).save(root / "train" / (FLUORESCENCE.format(well="r02c05").replace("ORIGINAL", "PREDICTED")))
    field = find_fields(root)["train0"]
    assert [int(p.split("z_depth-")[1].split(",")[0]) for p in map(str, field.brightfield)] == list(range(13))
    assert [int(load_brightfield(field)[z, 0, 0]) for z in range(N_PLANES)] == [z * 10 for z in range(N_PLANES)]
    report = preflight_field(field, root)
    assert report["errors"] == [] and report["n_files"] == 15 and (report["height"], report["width"]) == (40, 50)
    assert report["fluorescence_stats"]["green"]["mean"] == 5.0


def _field_report(tmp_path, mutate):
    root = tmp_path / "ds"
    make_field(root, "train", "r02c05", height=40, width=50)
    mutate(root / "train")
    return preflight_field(find_fields(root)["train0"], root, min_size=0)


def _plane(folder: Path, z: int) -> Path:
    return folder / BRIGHTFIELD.format(well="r02c05", z=z)


def test_preflight_rejects_corrupt_png_naming_the_file(tmp_path):
    report = _field_report(tmp_path, lambda d: _plane(d, 3).write_bytes(_plane(d, 3).read_bytes()[:50]))
    assert any("z_depth-3" in e and "cannot decode" in e for e in report["errors"])


def test_preflight_rejects_non_rgb_png(tmp_path):
    report = _field_report(tmp_path, lambda d: Image.fromarray(np.zeros((40, 50), np.uint8)).save(_plane(d, 4)))
    assert any("expected RGB" in e for e in report["errors"])


def test_preflight_rejects_size_mismatch(tmp_path):
    report = _field_report(tmp_path, lambda d: Image.fromarray(np.zeros((41, 50, 3), np.uint8)).save(_plane(d, 5)))
    assert any("disagree on (height, width)" in e for e in report["errors"])


def test_preflight_rejects_unequal_brightfield_channels(tmp_path):
    def mutate(d):
        rgb = np.asarray(Image.open(_plane(d, 6))).copy()
        rgb[0, 0, 2] ^= 255
        Image.fromarray(rgb).save(_plane(d, 6))

    assert any("not identical" in e for e in _field_report(tmp_path, mutate)["errors"])


def test_preflight_rejects_conflicting_acquisition_identity(tmp_path):
    def mutate(d):  # one plane claims a different acquisition year for the same well
        _plane(d, 7).rename(d / BRIGHTFIELD.format(well="r02c05", z=7).replace("year-2016", "year-2017"))

    assert any("conflicting acquisition identities" in e for e in _field_report(tmp_path, mutate)["errors"])


def test_preflight_reports_red_signal_as_warning_not_error(tmp_path):
    def mutate(d):
        path = d / FLUORESCENCE.format(well="r02c05")
        rgb = np.asarray(Image.open(path)).copy()
        rgb[..., 0] = 9
        Image.fromarray(rgb).save(path)

    report = _field_report(tmp_path, mutate)
    assert report["errors"] == [] and any("red fluorescence" in w for w in report["warnings"])


def test_preflight_rejects_field_smaller_than_crop(tmp_path):
    root = tmp_path / "ds"
    make_field(root, "train", "r02c05", height=40, width=50)
    report = preflight_field(find_fields(root)["train0"], root, min_size=64)
    assert any("smaller than the 64 px crop" in e for e in report["errors"])


def test_find_fields_rejects_prediction_posing_as_missing_target(tmp_path):
    root = tmp_path / "ds"
    make_field(root, "train", "r02c05")
    (root / "train" / FLUORESCENCE.format(well="r02c05")).unlink()  # only the PREDICTED reference remains
    with pytest.raises(PreflightError, match="expected 1 fluorescence file"):
        run_preflight(root, require_full_dataset=False)


def test_full_dataset_check_rejects_partial_copy(tmp_path):
    build_dataset(tmp_path / "ds")
    with pytest.raises(PreflightError, match="mapping differs"):
        run_preflight(tmp_path / "ds", require_full_dataset=True)


def test_manifest_digest_changes_with_any_pixel(tmp_path):
    root = build_dataset(tmp_path / "ds", n_train=3)
    _, _, manifest = run_preflight(root, require_full_dataset=False)
    path = _plane(root / "train", 2)
    rgb = np.asarray(Image.open(path)).copy()
    rgb[0, 0] ^= 1  # flip one bit in every channel (keeps brightfield RGB equal)
    Image.fromarray(rgb).save(path)
    _, _, changed = run_preflight(root, require_full_dataset=False)
    assert manifest["digest"] == manifest_digest(manifest) != changed["digest"]


@pytest.mark.parametrize("flip_x,flip_y", [(False, False), (True, False), (False, True), (True, True)])
def test_paired_crop_keeps_input_and_target_aligned(flip_x, flip_y):
    stack = np.zeros((13, 50, 60), np.uint8)
    target = np.zeros((2, 50, 60), np.uint8)
    stack[:, 20, 33] = 200  # marked pixel in every input plane and both target channels
    target[:, 20, 33] = 200
    crop_x, crop_y = paired_crop(stack, target, 10, 25, 16, flip_x, flip_y)
    for plane in range(13):
        assert np.argwhere(crop_x[plane] == 200).tolist() == np.argwhere(crop_y[0] == 200).tolist()
    row, col = np.argwhere(crop_y[0] == 200)[0]
    expected_row = 20 - 10 if not flip_y else 16 - 1 - (20 - 10)
    expected_col = 33 - 25 if not flip_x else 16 - 1 - (33 - 25)
    assert (row, col) == (expected_row, expected_col)
    assert crop_x.flags["C_CONTIGUOUS"] and crop_x.shape == (13, 16, 16) and crop_y.shape == (2, 16, 16)


def _fields_and_sizes(tmp_path, n_train=6):
    root = build_dataset(tmp_path / "ds", n_train=n_train)
    fields = [f for f in find_fields(root).values() if f.split == "train"]
    return fields, {f.id: (64, 80) for f in fields}


def test_epoch_plan_is_seeded_bounded_and_single_field_per_crop(tmp_path):
    fields, sizes = _fields_and_sizes(tmp_path)
    plan = plan_epoch(fields, sizes, 5, TILE, 4, np.random.default_rng(1))
    again = plan_epoch(fields, sizes, 5, TILE, 4, np.random.default_rng(1))
    assert [[(f.id, *rest) for f, *rest in g] for g in plan] == [[(f.id, *rest) for f, *rest in g] for g in again]
    assert all(spec[5] == 0 for g in plan for spec in g)  # no quarter turns unless asked for
    assert sum(len(g) for g in plan) == len(fields) * 5
    assert all(len({f.id for f, *_ in g}) <= 4 for g in plan)  # at most cache_fields fields per group
    for g in plan:
        for field, y, x, *_ in g:
            height, width = sizes[field.id]
            assert 0 <= y <= height - TILE and 0 <= x <= width - TILE


def test_cache_is_bounded_and_each_field_loads_once_per_epoch(tmp_path):
    fields, sizes = _fields_and_sizes(tmp_path)
    cache = FieldCache(capacity=3)
    rng = np.random.default_rng(0)
    n = 0
    for xb, yb in train_module.epoch_batches(fields, sizes, 4, TILE, 5, 3, cache, rng):
        assert xb.dtype == np.float32 and 0.0 <= xb.min() and xb.max() <= 1.0
        assert xb.shape[1:] == (13, TILE, TILE) and yb.shape[1:] == (2, TILE, TILE)
        assert len(cache._items) <= 3
        n += len(xb)
    assert n == len(fields) * 4 and cache.loads == len(fields)


def test_uint8_tiles_through_run_tiles_match_normalize_then_model(tmp_path):
    torch.manual_seed(0)
    model = UNet(base_width=8).eval()
    tiles = np.random.default_rng(0).integers(0, 256, (3, 13, 32, 32), dtype=np.uint8)
    via_pipeline, _ = run_tiles(model, tiles, torch.device("cpu"), 2)
    with torch.inference_mode():
        manual = model(torch.from_numpy(normalize(tiles))).numpy()
    np.testing.assert_allclose(via_pipeline, manual, atol=1e-6)
    with pytest.raises(TypeError):
        run_tiles(model, normalize(tiles), torch.device("cpu"), 2)  # already normalized floats are rejected


@pytest.mark.parametrize("flag,value", [
    ("--val-fields", "0"), ("--val-fields", "-1"), ("--val-fields", "22"), ("--epochs", "0"), ("--batch", "0"),
    ("--crops-per-field", "0"), ("--lr", "0"), ("--lr", "-1e-3"), ("--tile", "30"), ("--overlap", "-1"),
    ("--overlap", "128"), ("--patience", "0"), ("--cache-fields", "0"),
])
def test_check_args_rejects_bad_values(flag, value):
    args = build_parser().parse_args([f"{flag}={value}"])  # = form so '-1e-3' is a value, not a flag
    with pytest.raises(ValueError):
        check_args(args, n_train_fields=22)


def test_check_args_accepts_baseline_settings():
    check_args(build_parser().parse_args(["--seed", "438", "--batch", "4"]), n_train_fields=22)


def test_split_uses_last_validation_fields_of_train_only(tmp_path):
    root = build_dataset(tmp_path / "ds", n_train=6)
    fields = find_fields(root)
    train, val = split_fields(fields, 2)
    assert [f.id for f in train] == ["train0", "train1", "train2", "train3"]
    assert [f.id for f in val] == ["train4", "train5"]
    assert all(f.split == "train" for f in train + val)


def test_test_field_in_split_is_refused(tmp_path):
    root = build_dataset(tmp_path / "ds", n_train=3)
    fields = find_fields(root)
    with pytest.raises(AssertionError, match="test0"):
        assert_no_test_fields([fields["train0"], fields["test0"]])


def test_run_writes_records_and_checkpoint_loads_strictly(tmp_path):
    root = build_dataset(tmp_path / "ds")
    run_dir = tmp_path / "run"
    best = train_module.main(run_args(root, run_dir, "--out", str(tmp_path / "ckpt" / "m.pt")))
    assert best == tmp_path / "ckpt" / "m.pt" and best.exists()
    for name in ("best.pt", "best.json", "resume.pt", "log.jsonl", "data_manifest.json", "run_manifest.json", "status.json"):
        assert (run_dir / name).exists(), name
    assert not list(run_dir.glob("*.tmp"))
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "completed"
    sidecar = json.loads((run_dir / "best.json").read_text())
    from vspipe.preflight import sha256_file
    assert sidecar["sha256"] == sha256_file(run_dir / "best.pt") == sha256_file(best)
    model = load_checkpoint(best)  # strict load, eval mode
    assert model.config == sidecar["config"] and not model.training
    rows = read_log(run_dir)
    assert [r["epoch"] for r in rows] == [1, 2]
    assert rows[0]["peak_gpu_allocated_bytes"] is None  # missing measurement is null, never 0
    assert rows[0]["samples_seen"] == 3 * 4 and rows[1]["samples_seen"] == 2 * 3 * 4  # 3 optimization fields x 4
    manifest = json.loads((run_dir / "data_manifest.json").read_text())
    assert manifest["split"]["test_untouched"] == ["test0"]
    assert {f["id"] for f in manifest["fields"]} == {"train0", "train1", "train2", "train3", "train4"}  # no test0 read


def test_run_never_reads_test_fields(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    opened = []
    real = train_module.load_brightfield
    monkeypatch.setattr(train_module, "load_brightfield", lambda f: (opened.append(f.id), real(f))[1])
    train_module.main(run_args(root, tmp_path / "run"))
    assert opened and not any(i.startswith("test") for i in opened)
    assert not any("test" in rel for f in json.loads((tmp_path / "run" / "data_manifest.json").read_text())["fields"]
                   for rel in f["files"])


def test_run_refuses_existing_run_dir_and_existing_out(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "1"))
    with pytest.raises(FileExistsError):
        train_module.main(run_args(root, tmp_path / "run", "--epochs", "1"))
    existing = tmp_path / "taken.pt"
    existing.write_bytes(b"someone else's checkpoint")
    with pytest.raises(FileExistsError):
        train_module.main(run_args(root, tmp_path / "run2", "--out", str(existing)))
    assert existing.read_bytes() == b"someone else's checkpoint" and not (tmp_path / "run2").exists()


def test_dry_run_writes_nothing(tmp_path, capsys):
    root = build_dataset(tmp_path / "ds")
    assert train_module.main(run_args(root, tmp_path / "run", "--dry-run")) is None
    assert not (tmp_path / "run").exists() and "dry run ok" in capsys.readouterr().out


def test_early_stopping_after_patience(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    calls = {"n": 0}
    real = train_module.aggregate_validation

    def worsening(rows):
        calls["n"] += 1
        out = real(rows)
        out["validation_mse_mean"] = 0.1 * calls["n"]  # best at epoch 1, then worse every epoch
        return out

    monkeypatch.setattr(train_module, "aggregate_validation", worsening)
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "10", "--patience", "2"))
    assert [r["epoch"] for r in read_log(tmp_path / "run")] == [1, 2, 3]
    status = json.loads((tmp_path / "run" / "status.json").read_text())
    assert status["state"] == "early_stopped" and status["best_epoch"] == 1


def test_non_finite_validation_stops_and_is_recorded(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    real = train_module.aggregate_validation
    monkeypatch.setattr(train_module, "aggregate_validation",
                        lambda rows: {**real(rows), "validation_mse_mean": float("nan")})
    with pytest.raises(FloatingPointError):
        train_module.main(run_args(root, tmp_path / "run"))
    run_dir = tmp_path / "run"
    assert json.loads((run_dir / "status.json").read_text())["state"] == "failed"
    assert not (run_dir / "best.pt").exists()  # a NaN epoch is never saved as best


def test_resume_matches_an_uninterrupted_run(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "straight", "--epochs", "4"))
    train_module.main(run_args(root, tmp_path / "split", "--epochs", "2"))
    train_module.main(["--data", str(root), "--val-fields", "2", "--epochs", "4", "--crops-per-field", "4",
                       "--batch", "3", "--tile", str(TILE), "--overlap", str(OVERLAP), "--base-width", "8",
                       "--seed", "438", "--resume", str(tmp_path / "split"), "--allow-partial-dataset"])
    a = torch.load(tmp_path / "straight" / "resume.pt", weights_only=True)
    b = torch.load(tmp_path / "split" / "resume.pt", weights_only=True)
    assert a["epoch"] == b["epoch"] == 4 and a["step"] == b["step"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], atol=1e-6, rtol=0)
    straight, split = read_log(tmp_path / "straight"), read_log(tmp_path / "split")
    assert [r["epoch"] for r in split] == [1, 2, 3, 4]
    np.testing.assert_allclose([r["train_mse"] for r in straight], [r["train_mse"] for r in split], atol=1e-6)


def test_resume_refuses_incompatible_config(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "1"))
    with pytest.raises(RuntimeError, match="config digest differs"):
        train_module.main(["--data", str(root), "--val-fields", "2", "--epochs", "3", "--crops-per-field", "4",
                           "--batch", "3", "--tile", str(TILE), "--overlap", str(OVERLAP), "--base-width", "8",
                           "--seed", "438", "--lr", "0.01", "--resume", str(tmp_path / "run"),
                           "--allow-partial-dataset"])


def test_resume_refuses_changed_data(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "1"))
    plane = root / "train" / BRIGHTFIELD.format(well=EXPECTED_TRAIN_WELLS[0], z=0)
    rgb = np.asarray(Image.open(plane)).copy()
    rgb[0, 0] ^= 1  # flip one bit in every channel (keeps brightfield RGB equal)
    Image.fromarray(rgb).save(plane)
    with pytest.raises(RuntimeError, match="differs from the frozen manifest"):
        train_module.main(["--data", str(root), "--val-fields", "2", "--epochs", "3", "--crops-per-field", "4",
                           "--batch", "3", "--tile", str(TILE), "--overlap", str(OVERLAP), "--base-width", "8",
                           "--seed", "438", "--resume", str(tmp_path / "run"), "--allow-partial-dataset"])


@pytest.mark.parametrize("batch", [1, 2])
def test_default_model_shape_range_and_finite_at_256(batch):
    torch.manual_seed(0)
    model = UNet().eval()
    x = torch.rand(batch, 13, 256, 256)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (batch, 2, 256, 256) and torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1


def test_gradients_are_finite_and_parameters_change_after_a_step():
    torch.manual_seed(0)
    model = UNet(base_width=8).train()
    before = {k: v.clone() for k, v in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss = torch.nn.functional.mse_loss(model(torch.rand(2, 13, 32, 32)), torch.rand(2, 2, 32, 32))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert all(not torch.equal(before[k], p) for k, p in model.named_parameters())


def test_batchnorm_buffers_move_in_train_mode_and_freeze_in_eval_mode():
    torch.manual_seed(0)
    model = UNet(base_width=8).train()
    buffers = lambda: [b.clone() for n, b in model.named_buffers() if "running" in n]  # noqa: E731
    start = buffers()
    model(torch.rand(2, 13, 32, 32) * 3)
    trained = buffers()
    assert any(not torch.equal(a, b) for a, b in zip(start, trained))
    model.eval()
    with torch.inference_mode():
        model(torch.rand(2, 13, 32, 32))
    assert all(torch.equal(a, b) for a, b in zip(trained, buffers()))


def test_one_fixed_crop_is_learned_within_200_steps_in_train_and_eval_mode():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.random((2, 13, 64, 64), dtype=np.float32))
    y = torch.sigmoid(torch.nn.functional.avg_pool2d(x[:, :2], 5, 1, 2) * 6 - 3)  # structured, learnable target
    model = UNet(base_width=16).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(200):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] <= 0.5 * losses[0], (losses[0], losses[-1])
    model.eval()
    with torch.inference_mode():
        eval_loss = torch.nn.functional.mse_loss(model(x), y).item()
    assert eval_loss <= 0.5 * losses[0], (losses[0], eval_loss)  # eval mode with running buffers also learned it


def test_checkpoint_reload_in_a_fresh_process_matches_fixed_input(tmp_path):
    torch.manual_seed(2)
    model = UNet(base_width=8).train()
    model(torch.rand(2, 13, 32, 32))  # move BatchNorm buffers away from their initial values
    model.eval()
    path = tmp_path / "c.pt"
    save_checkpoint(model, path)
    x = np.random.default_rng(3).random((1, 13, 32, 32), dtype=np.float32)
    np.save(tmp_path / "x.npy", x)
    repo = Path(__file__).resolve().parent.parent
    code = (f"import sys; sys.path.insert(0, {str(repo)!r}); import numpy as np, torch; "
            "from vspipe.model import load_checkpoint; "
            f"m = load_checkpoint({str(path)!r}, map_location='cpu'); "
            f"assert not m.training; y = m(torch.from_numpy(np.load({str(tmp_path / 'x.npy')!r}))); "
            f"np.save({str(tmp_path / 'y.npy')!r}, y.detach().numpy()); print(m.config)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=tmp_path)
    with torch.inference_mode():
        expected = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(np.load(tmp_path / "y.npy"), expected, atol=1e-6)
    assert str(model.config) in out.stdout
    assert set(torch.load(path, weights_only=True)) == {"config", "state_dict"}


@pytest.mark.parametrize("height,width", [(10, 12), (32, 32), (100, 120), (224, 448), (225, 449)])
def test_coordinate_ramp_survives_tiling_including_smaller_than_one_tile(height, width):
    ramp = (np.arange(height)[:, None] * 1000 + np.arange(width)[None, :]).astype(np.float32)
    image = np.stack([ramp, ramp + 0.5])
    tiles, coords = tile(image, 32, 4)
    np.testing.assert_array_equal(untile(tiles[:, :, :, :], coords, height, width, 4), image)


def test_constant_predictor_covers_every_pixel_at_boundaries():
    for height, width in [(31, 31), (100, 120), (225, 449)]:
        tiles, coords = tile(np.zeros((1, height, width), np.float32), 32, 4)
        ones = np.ones((len(tiles), 2, 32, 32), np.float32)
        assert (untile(ones, coords, height, width, 4) == 1).all()


def test_metric_sanity_identical_and_unequal_constants():
    rng = np.random.default_rng(0)
    image = rng.random((2, 40, 50)).astype(np.float32)
    same = score(image, image)
    assert same["mse"] == 0.0 and same["mse_green"] == 0.0 and same["ssim_green"] == pytest.approx(1.0)
    low, high = np.zeros((2, 40, 50), np.float32), np.full((2, 40, 50), 0.5, np.float32)
    result = score(low, high)
    assert result["mse"] == pytest.approx(0.25) and result["ssim_green"] < 1.0
    assert all(np.isfinite(v) for v in result.values())
    with pytest.raises(ValueError):
        score(low, high[:, :39])


def _resume_args(data, run_dir, *extra):
    return ["--data", str(data), "--val-fields", "2", "--crops-per-field", "4", "--batch", "3", "--tile", str(TILE),
            "--overlap", str(OVERLAP), "--base-width", "8", "--seed", "438", "--resume", str(run_dir),
            "--allow-partial-dataset", *extra]


_REAL_AGGREGATE = train_module.aggregate_validation  # captured once, so repeated patches never wrap each other


def _scripted_validation(monkeypatch, values):
    it = iter(values)
    monkeypatch.setattr(train_module, "aggregate_validation",
                        lambda rows: {**_REAL_AGGREGATE(rows), "validation_mse_mean": next(it)})


def test_crash_between_best_save_and_resume_save_replays_the_same_improvement(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    values = [0.5, 0.4, 0.3, 0.35, 0.36, 0.37, 0.38]
    _scripted_validation(monkeypatch, values)
    train_module.main(run_args(root, tmp_path / "straight", "--epochs", "7", "--patience", "2"))
    straight = read_log(tmp_path / "straight")

    run = tmp_path / "crashed"
    _scripted_validation(monkeypatch, values[:2])
    train_module.main(run_args(root, run, "--epochs", "2", "--patience", "2"))
    after_epoch_2 = (run / "resume.pt").read_bytes()
    _scripted_validation(monkeypatch, values[2:3])
    train_module.main(_resume_args(root, run, "--epochs", "3", "--patience", "2"))
    (run / "resume.pt").write_bytes(after_epoch_2)  # crash: best.pt/best.json/log of epoch 3 exist, resume.pt does not
    _scripted_validation(monkeypatch, values[2:])
    train_module.main(_resume_args(root, run, "--epochs", "7", "--patience", "2"))
    resumed = read_log(run)
    assert [r["epoch"] for r in resumed] == [r["epoch"] for r in straight] == [1, 2, 3, 4, 5]
    assert [r["improved"] for r in resumed] == [r["improved"] for r in straight] == [True, True, True, False, False]
    assert json.loads((run / "status.json").read_text())["best_epoch"] == 3


def test_resume_refuses_changed_cache_fields(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "1"))
    with pytest.raises(RuntimeError, match="config digest differs"):
        train_module.main(_resume_args(root, tmp_path / "run", "--epochs", "2", "--cache-fields", "1"))


def test_resume_never_overwrites_a_foreign_out_and_requires_the_same_out(tmp_path):
    root = build_dataset(tmp_path / "ds")
    out = tmp_path / "ckpt" / "m.pt"
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "1", "--out", str(out)))
    precious = tmp_path / "precious.pt"
    precious.write_bytes(b"precious")
    with pytest.raises(ValueError, match="same --out"):
        train_module.main(_resume_args(root, tmp_path / "run", "--epochs", "2", "--out", str(precious)))
    with pytest.raises(ValueError, match="same --out"):
        train_module.main(_resume_args(root, tmp_path / "run", "--epochs", "2"))
    out.write_bytes(b"someone replaced it")
    with pytest.raises(FileExistsError, match="not one of this run's checkpoints"):
        train_module.main(_resume_args(root, tmp_path / "run", "--epochs", "2", "--out", str(out)))
    assert precious.read_bytes() == b"precious" and out.read_bytes() == b"someone replaced it"
    with pytest.raises(ValueError, match="--run-dir cannot be combined"):
        train_module.main(_resume_args(root, tmp_path / "run", "--epochs", "2", "--run-dir", str(tmp_path / "x")))


def test_torn_last_log_line_does_not_block_resume(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "1"))
    with open(tmp_path / "run" / "log.jsonl", "a") as handle:
        handle.write('{"run": "x", "epo')
    train_module.main(_resume_args(root, tmp_path / "run", "--epochs", "2"))
    assert [r["epoch"] for r in read_log(tmp_path / "run")] == [1, 2]


@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_signal_records_interrupted_status(tmp_path, signame):
    import os
    import signal
    import time

    root = build_dataset(tmp_path / "ds")
    run = tmp_path / "run"
    repo = Path(__file__).resolve().parent.parent
    proc = subprocess.Popen([sys.executable, "-m", "vspipe.train", *run_args(root, run, "--epochs", "1000",
                                                                              "--patience", "1000")],
                            cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 120
    while not (run / "log.jsonl").exists() and time.time() < deadline and proc.poll() is None:
        time.sleep(0.2)
    assert proc.poll() is None, "training exited before it could be interrupted"
    os.kill(proc.pid, getattr(signal, signame))
    proc.wait(timeout=60)
    status = json.loads((run / "status.json").read_text())
    assert status["state"] == "interrupted" and "signal" in status["error"]


def test_changed_data_file_mid_run_is_caught(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    real = train_module.load_brightfield
    target = root / "train" / BRIGHTFIELD.format(well=EXPECTED_TRAIN_WELLS[1], z=3)

    def tamper_then_load(field):  # the file changes after the preflight hashed it
        if target.exists() and field.well == EXPECTED_TRAIN_WELLS[1]:
            rgb = np.asarray(Image.open(target)).copy()
            rgb[0, 0] ^= 1
            Image.fromarray(rgb).save(target)
        return real(field)

    monkeypatch.setattr(train_module, "load_brightfield", tamper_then_load)
    with pytest.raises(RuntimeError, match="changed since the data manifest was frozen"):
        train_module.main(run_args(root, tmp_path / "run"))


def test_records_use_absolute_paths_and_real_argv(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    monkeypatch.chdir(tmp_path)
    args = run_args(root, Path("relrun"), "--epochs", "1")
    train_module.main(args)
    best = json.loads((tmp_path / "relrun" / "best.json").read_text())
    assert Path(best["checkpoint"]).is_absolute()
    manifest = json.loads((tmp_path / "relrun" / "run_manifest.json").read_text())
    assert manifest["argv"] == args
    assert len((tmp_path / "relrun" / "invocations.jsonl").read_text().splitlines()) == 1


def test_torn_best_copy_is_repaired_on_resume(tmp_path):
    from vspipe.preflight import sha256_file

    root = build_dataset(tmp_path / "ds")
    run = tmp_path / "run"
    train_module.main(run_args(root, run, "--epochs", "1"))
    (run / "best.pt").write_bytes(b"torn")  # crash inside the best.pt copy
    train_module.main(_resume_args(root, run, "--epochs", "2"))
    best = json.loads((run / "best.json").read_text())
    status = json.loads((run / "status.json").read_text())
    assert sha256_file(run / "best.pt") == best["sha256"] == status["best_sha256"] == sha256_file(best["checkpoint"])


def test_lagging_out_copy_of_our_own_checkpoint_is_refreshed(tmp_path, monkeypatch):
    from vspipe.preflight import sha256_file

    root = build_dataset(tmp_path / "ds")
    run, out = tmp_path / "run", tmp_path / "ckpt" / "m.pt"
    _scripted_validation(monkeypatch, [0.5, 0.4])
    train_module.main(run_args(root, run, "--epochs", "2", "--out", str(out)))
    out.write_bytes((run / "best_epoch001.pt").read_bytes())  # crash before the epoch-2 copy reached --out
    _scripted_validation(monkeypatch, [0.45])
    train_module.main(_resume_args(root, run, "--epochs", "3", "--out", str(out)))
    assert sha256_file(out) == json.loads((run / "best.json").read_text())["sha256"]


def test_failure_while_preparing_is_recorded(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")

    def broken(field, expected):
        raise MemoryError("simulated while loading validation fields")

    monkeypatch.setattr(train_module, "load_verified", broken)
    with pytest.raises(MemoryError):
        train_module.main(run_args(root, tmp_path / "run"))
    assert json.loads((tmp_path / "run" / "status.json").read_text())["state"] == "failed"


def test_second_writer_is_refused_by_the_run_lock(tmp_path):
    root = build_dataset(tmp_path / "ds")
    run = tmp_path / "run"
    train_module.main(run_args(root, run, "--epochs", "1"))
    held = train_module.acquire_run_lock(run.resolve())  # another process is still training this run
    try:
        with pytest.raises(RuntimeError, match="in use by another process"):
            train_module.main(_resume_args(root, run, "--epochs", "2"))
    finally:
        held.close()
    train_module.main(_resume_args(root, run, "--epochs", "2"))  # works once the lock is released


def test_non_identical_replay_keeps_the_recorded_best_and_patience(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    run = tmp_path / "run"
    _scripted_validation(monkeypatch, [0.5, 0.4])
    train_module.main(run_args(root, run, "--epochs", "2", "--patience", "2"))
    after_epoch_2 = (run / "resume.pt").read_bytes()
    _scripted_validation(monkeypatch, [0.3])
    train_module.main(_resume_args(root, run, "--epochs", "3", "--patience", "2"))
    recorded = json.loads((run / "best.json").read_text())
    (run / "resume.pt").write_bytes(after_epoch_2)  # crash after epoch 3's best save
    _scripted_validation(monkeypatch, [0.31, 0.35, 0.36, 0.37])  # the re-run of epoch 3 is not bit-identical
    train_module.main(_resume_args(root, run, "--epochs", "7", "--patience", "2"))
    status = json.loads((run / "status.json").read_text())
    assert status["state"] == "early_stopped" and status["epoch"] == 5 and status["best_epoch"] == 3
    assert json.loads((run / "best.json").read_text()) == recorded  # crashed branch's epoch-3 checkpoint stays best


@pytest.mark.parametrize("turns", [1, 2, 3])
@pytest.mark.parametrize("flip_x,flip_y", [(False, False), (True, True)])
def test_paired_quarter_turns_keep_input_and_target_aligned(turns, flip_x, flip_y):
    stack = np.zeros((13, 50, 60), np.uint8)
    target = np.zeros((2, 50, 60), np.uint8)
    stack[:, 21, 30] = 200
    target[:, 21, 30] = 200
    crop_x, crop_y = paired_crop(stack, target, 10, 25, 16, flip_x, flip_y, turns)
    assert crop_x.shape == (13, 16, 16) and crop_y.shape == (2, 16, 16)
    reference = target[0, 10:26, 25:41]
    if flip_x:
        reference = reference[:, ::-1]
    if flip_y:
        reference = reference[::-1, :]
    reference = np.rot90(reference, turns)
    np.testing.assert_array_equal(crop_y[0], reference)
    for plane in range(13):
        np.testing.assert_array_equal(crop_x[plane], crop_y[0])  # identical transform on every input plane


def test_rot90_plan_draws_all_quarter_turns(tmp_path):
    fields, sizes = _fields_and_sizes(tmp_path)
    plan = plan_epoch(fields, sizes, 20, TILE, 3, np.random.default_rng(5), rot90=True)
    assert {spec[5] for g in plan for spec in g} == {0, 1, 2, 3}


def test_digest_without_new_options_is_unchanged_from_v1():
    args = build_parser().parse_args(["--seed", "438", "--batch", "4"])
    import hashlib
    core = {k: getattr(args, k) for k in ("seed", "lr", "batch", "tile", "overlap", "base_width", "depth",
                                          "crops_per_field", "val_fields", "cache_fields")}
    core["data_manifest_digest"] = "d"
    assert train_module.config_digest(args, "d") == hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    for extra in (["--rot90"], ["--ema", "0.99"], ["--lr-schedule", "cosine"]):
        assert train_module.config_digest(build_parser().parse_args(["--seed", "438", "--batch", "4", *extra]), "d") \
            != train_module.config_digest(args, "d")


@pytest.mark.parametrize("flag,value", [("--min-lr", "0.001"), ("--min-lr", "-1"), ("--ema", "1.0"), ("--ema", "-0.1")])
def test_check_args_rejects_bad_recipe_values(flag, value):
    with pytest.raises(ValueError):
        check_args(build_parser().parse_args([f"{flag}={value}", "--lr", "0.001"]), n_train_fields=22)


RECIPE = ["--lr-schedule", "cosine", "--min-lr", "1e-5", "--rot90", "--ema", "0.9"]


def test_cosine_schedule_is_logged_per_epoch(tmp_path):
    import math as _math

    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "run", "--epochs", "4", "--patience", "10", *RECIPE))
    rows = read_log(tmp_path / "run")
    expected = [1e-5 + (1e-3 - 1e-5) * (1 + _math.cos(_math.pi * e / 3)) / 2 for e in range(4)]  # ends at min-lr
    np.testing.assert_allclose([r["learning_rate"] for r in rows], expected, rtol=1e-9)
    assert rows[-1]["learning_rate"] == pytest.approx(1e-5)
    assert all(r["validated_weights"] == "ema" and r["raw_validation_mse_mean"] > 0 for r in rows)


def test_ema_checkpoint_is_a_plain_unet_that_loads_strictly_and_differs_from_raw(tmp_path):
    root = build_dataset(tmp_path / "ds")
    run = tmp_path / "run"
    train_module.main(run_args(root, run, "--epochs", "2", *RECIPE))
    best = json.loads((run / "best.json").read_text())
    assert best["weights"] == "ema"
    model = load_checkpoint(best["checkpoint"])  # strict: keys are UNet keys, no "module." prefix
    saved = torch.load(best["checkpoint"], weights_only=True)["state_dict"]
    assert not any(k.startswith("module.") or k == "n_averaged" for k in saved)
    raw = torch.load(run / "resume.pt", weights_only=True)["model"]
    if best["epoch"] == 2:
        assert any(not torch.equal(saved[k], raw[k]) for k in saved)  # the EMA, not the raw weights, was saved
    assert model.config == best["config"]


def test_interrupted_recipe_run_resumes_to_the_uninterrupted_result(tmp_path, monkeypatch):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "straight", "--epochs", "4", "--patience", "10", *RECIPE))
    calls = {"n": 0}

    def stop_in_epoch_3(rows):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt  # dies inside epoch 3, after epoch 2's resume state was saved
        return _REAL_AGGREGATE(rows)

    monkeypatch.setattr(train_module, "aggregate_validation", stop_in_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        train_module.main(run_args(root, tmp_path / "split", "--epochs", "4", "--patience", "10", *RECIPE))
    assert json.loads((tmp_path / "split" / "status.json").read_text())["state"] == "interrupted"
    monkeypatch.setattr(train_module, "aggregate_validation", _REAL_AGGREGATE)
    train_module.main(_resume_args(root, tmp_path / "split", "--epochs", "4", "--patience", "10", *RECIPE))
    a = torch.load(tmp_path / "straight" / "resume.pt", weights_only=True)
    b = torch.load(tmp_path / "split" / "resume.pt", weights_only=True)
    for part in ("model", "ema"):
        for key in a[part]:
            torch.testing.assert_close(a[part][key], b[part][key], atol=1e-6, rtol=0)
    assert a["scheduler"]["last_epoch"] == b["scheduler"]["last_epoch"] == 4
    np.testing.assert_allclose([r["validation_mse_mean"] for r in read_log(tmp_path / "straight")],
                               [r["validation_mse_mean"] for r in read_log(tmp_path / "split")], atol=1e-6)
    with pytest.raises(RuntimeError, match="config digest differs"):  # cosine fixes the epoch count
        train_module.main(_resume_args(root, tmp_path / "split", "--epochs", "6", "--patience", "10", *RECIPE))


def test_ema_update_warms_up_and_copies_integer_buffers():
    update = train_module.make_ema_update(0.999)
    ema, current = [torch.zeros(3)], [torch.ones(3)]
    update(ema, current, torch.tensor(1))  # second update: decay_t = 2/11, so most of the new weights are taken
    torch.testing.assert_close(ema[0], torch.full((3,), 9 / 11))
    late_ema, late_current = [torch.zeros(1)], [torch.ones(1)]
    update(late_ema, late_current, torch.tensor(100000))  # warm-up over: plain decay
    torch.testing.assert_close(late_ema[0], torch.full((1,), 1 - 0.999))
    counts = [torch.tensor(3)]
    update(counts, [torch.tensor(20)], torch.tensor(5))
    assert int(counts[0]) == 20


def test_ema_weights_track_the_trained_weights_quickly(tmp_path):
    root = build_dataset(tmp_path / "ds")
    run = tmp_path / "run"
    train_module.main(run_args(root, run, "--epochs", "3", "--patience", "10", "--ema", "0.999"))
    state = torch.load(run / "resume.pt", weights_only=True)
    torch.manual_seed(438)
    start = train_module.UNet(base_width=8)  # same seed as the run: the random starting weights
    key = "encoders.0.block.0.weight"
    moved_raw = (state["model"][key] - start.state_dict()[key]).norm()
    moved_ema = (state["ema"]["module." + key] - start.state_dict()[key]).norm()
    assert moved_ema > 0.5 * moved_raw  # without warm-up this ratio was about 0.01 at decay 0.999


def test_l1_loss_trains_and_still_logs_train_mse(tmp_path):
    root = build_dataset(tmp_path / "ds")
    train_module.main(run_args(root, tmp_path / "mse", "--epochs", "1"))
    train_module.main(run_args(root, tmp_path / "l1", "--epochs", "1", "--loss", "l1"))
    mse_row, l1_row = read_log(tmp_path / "mse")[0], read_log(tmp_path / "l1")[0]
    assert 0 < l1_row["train_mse"] < 1 and l1_row["train_mse"] != mse_row["train_mse"]
    assert json.loads((tmp_path / "l1" / "run_manifest.json").read_text())["args"]["loss"] == "l1"
