import numpy as np
import pytest
import torch

from vspipe.model import IN_CHANNELS, OUT_CHANNELS, build_model, count_parameters, load_checkpoint, save_checkpoint
from vspipe.process import resolve_device, run_tiles


def test_forward_shape():
    model = build_model(seed=0, base_width=8, depth=2)
    x = torch.rand(4, IN_CHANNELS, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (4, OUT_CHANNELS, 64, 64)
    assert 0.0 <= float(y.min()) and float(y.max()) <= 1.0
    assert count_parameters(model) > 0


def test_tile_size_must_match_depth():
    model = build_model(seed=0, base_width=8, depth=3)
    with pytest.raises(ValueError):
        model(torch.rand(1, IN_CHANNELS, 36, 36))


def test_seed_makes_weights_reproducible():
    a = build_model(seed=7, base_width=8)
    b = build_model(seed=7, base_width=8)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_checkpoint_round_trip(tmp_path):
    model = build_model(seed=3, base_width=8, depth=2)
    path = tmp_path / "model.pt"
    save_checkpoint(model, path)
    loaded = load_checkpoint(path)
    assert loaded.config == model.config
    x = torch.rand(2, IN_CHANNELS, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))


def test_run_tiles_cpu_timings_and_shape():
    model = build_model(seed=0, base_width=8, depth=2)
    tiles = np.random.default_rng(0).integers(0, 256, (10, IN_CHANNELS, 32, 32), dtype=np.uint8)
    preds, timings = run_tiles(model, tiles, resolve_device("cpu"), batch_size=4)
    assert preds.shape == (10, OUT_CHANNELS, 32, 32) and preds.dtype == np.float32
    assert timings.n_batches == 3
    assert timings.t_process > 0 and timings.t_h2d == 0 and timings.t_d2h == 0
