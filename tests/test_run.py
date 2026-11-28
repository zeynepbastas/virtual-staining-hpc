"""End-to-end smoke tests on a tiny synthetic dataset (no real data needed)."""

import csv

import pytest

from tests.test_data import make_field
from vspipe.run import CSV_COLUMNS, main


@pytest.fixture
def tiny_dataset(tmp_path):
    data = tmp_path / "vs_dataset"
    make_field(data, "test", "r03c04", height=150, width=200)
    make_field(data, "train", "r02c05", height=150, width=200)
    return data


def read_rows(csv_path):
    with open(csv_path, newline="") as handle:
        return list(csv.DictReader(handle))


def test_single_process_run_writes_rows(tiny_dataset, tmp_path):
    out = tmp_path / "raw"
    csv_path = main([
        "--data", str(tiny_dataset), "--fields", "test0", "train0",
        "--device", "cpu", "--batch", "8", "--workers", "1", "--threads", "1",
        "--tile", "64", "--overlap", "8", "--base-width", "8", "--trials", "2",
        "--out", str(out), "--images-dir", str(tmp_path / "images"),
        "--experiment", "pytest", "--member", "tester",
    ])
    rows = read_rows(csv_path)
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 4  # 2 fields x 2 trials
    assert {r["field"] for r in rows} == {"test0", "train0"}
    assert all(float(r["t_total"]) > 0 and float(r["t_process"]) > 0 for r in rows)
    assert all(r["t_h2d"] == "0.000000" for r in rows)
    assert rows[0]["n_tiles"] == "20"  # 150x200 with stride 48 -> 4 x 5 tiles
    assert (tmp_path / "images" / "tester" / "pytest" / "test0.png").exists()


def test_multi_worker_run(tiny_dataset, tmp_path):
    csv_path = main([
        "--data", str(tiny_dataset), "--fields", "test0",
        "--device", "cpu", "--batch", "8", "--workers", "2",
        "--tile", "64", "--overlap", "8", "--base-width", "8", "--trials", "1",
        "--out", str(tmp_path / "raw"), "--no-write",
        "--experiment", "pytest_pool", "--member", "tester",
    ])
    rows = read_rows(csv_path)
    assert len(rows) == 1
    assert rows[0]["workers"] == "2" and float(rows[0]["t_process"]) > 0
    assert rows[0]["t_write"] == "0.000000"


def test_pool_and_single_process_agree(tiny_dataset, tmp_path):
    """Same random weights, same tiles: the pool must produce the same image as one process."""
    import numpy as np
    from PIL import Image

    common = ["--data", str(tiny_dataset), "--fields", "test0", "--batch", "8", "--tile", "64", "--overlap", "8",
              "--base-width", "8", "--trials", "1", "--no-warmup", "--member", "tester",
              "--out", str(tmp_path / "raw")]
    main(common + ["--workers", "1", "--images-dir", str(tmp_path / "one"), "--experiment", "e"])
    main(common + ["--workers", "2", "--images-dir", str(tmp_path / "two"), "--experiment", "e"])
    a = np.asarray(Image.open(tmp_path / "one" / "tester" / "e" / "test0.png"))
    b = np.asarray(Image.open(tmp_path / "two" / "tester" / "e" / "test0.png"))
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_read_git_head_without_git_binary(tmp_path):
    from vspipe.run import read_git_head

    sha = "0123456789abcdef0123456789abcdef01234567"
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    assert read_git_head(tmp_path) == ""  # ref missing
    (git / "packed-refs").write_text(f"# pack-refs with: peeled\n{sha} refs/heads/main\n")
    assert read_git_head(tmp_path) == "0123456"  # packed ref
    (git / "refs" / "heads" / "main").write_text("fedcba9876543210fedcba9876543210fedcba98\n")
    assert read_git_head(tmp_path) == "fedcba9"  # loose ref wins
    (git / "HEAD").write_text(sha + "\n")
    assert read_git_head(tmp_path) == "0123456"  # detached HEAD
    assert read_git_head(tmp_path / "missing") == ""


def test_warmup_batch_is_capped_at_tiles_per_field(tmp_path):
    import argparse

    from vspipe.data import find_fields
    from vspipe.run import max_tiles_per_field, warmup_batch_size

    make_field(tmp_path, "test", "r03c04", height=40, width=60)
    make_field(tmp_path, "test", "r03c06", height=70, width=60)
    fields = list(find_fields(tmp_path).values())
    # tile 32, overlap 4 -> stride 24: 40x60 -> 2x3 = 6 tiles, 70x60 -> 3x3 = 9 tiles
    assert max_tiles_per_field(fields, 32, 4) == 9
    args = argparse.Namespace(batch=512, tile=32, overlap=4)
    assert warmup_batch_size(fields, args) == 9
    args.batch = 4
    assert warmup_batch_size(fields, args) == 4
