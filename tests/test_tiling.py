import numpy as np
import pytest

from vspipe.tiling import tile, tile_grid, untile


@pytest.mark.parametrize(
    "height,width,size,overlap",
    [
        (1934, 2574, 256, 16),  # the real field size
        (300, 400, 64, 8),      # not a multiple of the stride
        (257, 255, 256, 16),    # one pixel over and one under
        (50, 70, 32, 4),        # image smaller than one tile
        (224, 448, 256, 16),    # exact multiple of the stride
        (100, 100, 64, 0),      # no overlap at all
    ],
)
def test_round_trip_is_exact(height, width, size, overlap):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(3, height, width), dtype=np.uint8)
    tiles, coords = tile(image, size, overlap)
    n_y, n_x = tile_grid(height, width, size, overlap)
    assert tiles.shape == (n_y * n_x, 3, size, size)
    assert tiles.dtype == np.uint8
    assert len(coords) == n_y * n_x
    restored = untile(tiles, coords, height, width, overlap)
    assert restored.shape == image.shape
    assert np.array_equal(restored, image)


def test_real_field_tile_count():
    # 1934 x 2574 with 256 px tiles and 16 px overlap: stride 224 -> 9 x 12 tiles
    assert tile_grid(1934, 2574, 256, 16) == (9, 12)


def test_float_tiles_round_trip():
    image = np.random.default_rng(1).random((2, 90, 130), dtype=np.float32)
    tiles, coords = tile(image, 32, 4)
    assert np.array_equal(untile(tiles, coords, 90, 130, 4), image)


def test_overlap_too_large_is_rejected():
    with pytest.raises(ValueError):
        tile(np.zeros((1, 10, 10), dtype=np.uint8), 16, 8)


def test_coords_are_in_image():
    image = np.zeros((1, 300, 400), dtype=np.uint8)
    _, coords = tile(image, 64, 8)
    assert all(0 <= y < 300 and 0 <= x < 400 for y, x in coords)
    assert coords[0] == (0, 0)
