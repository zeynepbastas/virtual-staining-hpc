"""Cut an image into overlapping square tiles and stitch processed tiles back together.

Why overlap: a convolutional model gets its border pixels wrong because it cannot see past
the edge of the tile. So every tile carries `overlap` extra pixels on each side, the model
sees the whole tile, and only the center (size - 2 * overlap on each side) is written back.
Neighboring centers touch exactly, so the stitched image has no seams.

Coordinates: `coords[k] = (y, x)` is where the center of tile k lands in the ORIGINAL image.
The image is padded by `overlap` on the top and left, and by whatever is needed on the bottom
and right so that a whole number of centers covers the image. Padding is reflected so the
model does not see a hard black edge.
"""

from __future__ import annotations

import math

import numpy as np


def tile_stride(size: int, overlap: int) -> int:
    stride = size - 2 * overlap
    if stride <= 0:
        raise ValueError(f"tile size {size} must be larger than 2 * overlap ({2 * overlap})")
    return stride


def tile_grid(height: int, width: int, size: int, overlap: int) -> tuple[int, int]:
    """How many tiles down and across are needed to cover a height x width image."""
    stride = tile_stride(size, overlap)
    return math.ceil(height / stride), math.ceil(width / stride)


def tile(image: np.ndarray, size: int, overlap: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Split a (C, H, W) array into (N, C, size, size) tiles plus the center coordinates.

    Works for any dtype and keeps it (uint8 in, uint8 out), so the parent process can hand
    small uint8 tiles to workers and let them normalize.
    """
    if image.ndim != 3:
        raise ValueError(f"expected a (C, H, W) array, got shape {image.shape}")
    channels, height, width = image.shape
    stride = tile_stride(size, overlap)
    n_y, n_x = tile_grid(height, width, size, overlap)

    pad_bottom = n_y * stride + overlap - height
    pad_right = n_x * stride + overlap - width
    padded = np.pad(image, ((0, 0), (overlap, pad_bottom), (overlap, pad_right)), mode="reflect")

    tiles = np.empty((n_y * n_x, channels, size, size), dtype=image.dtype)
    coords: list[tuple[int, int]] = []
    k = 0
    for i in range(n_y):
        for j in range(n_x):
            y, x = i * stride, j * stride
            tiles[k] = padded[:, y : y + size, x : x + size]
            coords.append((y, x))
            k += 1
    return tiles, coords


def untile(
    tiles: np.ndarray,
    coords: list[tuple[int, int]],
    height: int,
    width: int,
    overlap: int,
) -> np.ndarray:
    """Write the centers of (N, C, size, size) tiles back into a (C, height, width) array."""
    if len(tiles) != len(coords):
        raise ValueError(f"{len(tiles)} tiles but {len(coords)} coordinates")
    size = tiles.shape[-1]
    stride = tile_stride(size, overlap)
    out = np.zeros((tiles.shape[1], height, width), dtype=tiles.dtype)
    for piece, (y, x) in zip(tiles, coords):
        center = piece[:, overlap : overlap + stride, overlap : overlap + stride]
        h = min(stride, height - y)
        w = min(stride, width - x)
        out[:, y : y + h, x : x + w] = center[:, :h, :w]
    return out
