import numpy as np
from PIL import Image

from tests.test_data import make_field
from vspipe.data import find_fields, load_fluorescence, to_rgb_uint8
from vspipe.triple import center_crop, display_high, main, stretch


def test_stretch_uses_same_scale_and_clips():
    truth = np.zeros((2, 4, 4), np.uint8)
    truth[0, 0, 0], truth[1, 0, 0] = 200, 100
    high = np.array([100.0, 50.0], np.float32)
    rgb = stretch(truth, high)
    assert rgb.shape == (4, 4, 3)
    assert rgb[0, 0, 1] == 1.0 and rgb[0, 0, 2] == 1.0  # clipped at the display max
    assert rgb[..., 0].max() == 0.0
    assert (display_high(np.zeros((2, 3, 3), np.uint8), 99.5) == 1.0).all()


def test_center_crop_never_exceeds_image():
    rows, cols = center_crop(np.zeros((40, 60)), 512)
    assert (rows.stop - rows.start, cols.stop - cols.start) == (40, 40)


def test_main_writes_figure(tmp_path):
    make_field(tmp_path, "test", "r03c04", height=40, width=60)
    field = find_fields(tmp_path)["test0"]
    pred = tmp_path / "pred.png"
    Image.fromarray(to_rgb_uint8(load_fluorescence(field).astype(np.float32) / 255.0)).save(pred)
    out = tmp_path / "fig.png"
    main(["--data", str(tmp_path), "--field", "test0", "--prediction", str(pred), "--crop", "16", "--out", str(out)])
    assert out.stat().st_size > 0
