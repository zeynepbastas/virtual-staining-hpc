"""Run tiles through the model on one device, in batches, with separate timers.

What is timed, per batch:
  t_h2d      copying the uint8 batch from host memory to the device (0 on cpu)
  t_process  normalizing (x / 255) and the forward pass, on the device
  t_d2h      copying the float32 prediction back to host memory (0 on cpu)

We move the tiles as uint8 and normalize on the device because that is what a sensible
deployment does (four times less data over the bus). On cpu the normalization also happens
inside t_process, so cpu and gpu are measured the same way.

GPU timing rules: a few warm-up batches once per process (`warm_up`; cudnn autotuning,
allocator growth and lazy initialization all happen there and would otherwise land in the
first timed batch), and a device synchronize before reading every clock, because GPU work
is asynchronous.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .model import UNet


def resolve_device(name: str) -> torch.device:
    """Turn "cpu", "cuda" or "mps" into a torch.device, with a clear error if it is missing."""
    if name == "cpu":
        return torch.device("cpu")
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False "
                               "(no GPU in this job, or a CPU-only PyTorch build)")
        return torch.device(name)
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested but the MPS backend is not available")
        return torch.device("mps")
    raise ValueError(f"unknown device {name!r}; use cpu, cuda or mps")


def synchronize(device: torch.device) -> None:
    """Wait for all queued work on the device, so perf_counter measures finished work."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def set_threads(threads: int) -> None:
    """Number of CPU threads PyTorch uses inside one process for one operation."""
    torch.set_num_threads(threads)


@dataclass
class ProcessTimings:
    t_process: float = 0.0
    t_h2d: float = 0.0
    t_d2h: float = 0.0
    n_batches: int = 0


def warm_up(model: UNet, device: torch.device, batch_size: int, tile_size: int, batches: int = 3) -> None:
    """Run a few untimed batches so one-time costs never land in a timed run.

    Call this once per process after the model is on its device. On a GPU this triggers
    cudnn autotuning, allocator growth and lazy initialization; on cpu it warms caches.
    """
    model = model.to(device)
    model.eval()
    dummy = torch.zeros((batch_size, model.config["in_channels"], tile_size, tile_size), dtype=torch.uint8, device=device)
    with torch.inference_mode():
        for _ in range(batches):
            model(dummy.float().div_(255.0))
    synchronize(device)


def run_tiles(
    model: UNet,
    tiles: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, ProcessTimings]:
    """Predict every tile. `tiles` is (N, C, size, size) uint8; returns (N, OUT, size, size) float32."""
    if tiles.dtype != np.uint8:
        raise TypeError(f"run_tiles expects uint8 tiles, got {tiles.dtype}")
    if batch_size < 1:
        raise ValueError("batch size must be at least 1")
    model = model.to(device)
    model.eval()
    timings = ProcessTimings()
    n_tiles = len(tiles)

    with torch.inference_mode():
        out: np.ndarray | None = None
        for start in range(0, n_tiles, batch_size):
            batch = torch.from_numpy(tiles[start : start + batch_size])

            if device.type == "cpu":
                x_u8 = batch
            else:
                t0 = time.perf_counter()
                x_u8 = batch.to(device)
                synchronize(device)
                timings.t_h2d += time.perf_counter() - t0

            t1 = time.perf_counter()
            y = model(x_u8.float().div_(255.0))
            synchronize(device)
            timings.t_process += time.perf_counter() - t1

            if device.type == "cpu":
                y_np = y.numpy()
            else:
                t2 = time.perf_counter()
                y_np = y.cpu().numpy()
                timings.t_d2h += time.perf_counter() - t2

            if out is None:
                out = np.empty((n_tiles, *y_np.shape[1:]), dtype=np.float32)
            out[start : start + len(y_np)] = y_np
            timings.n_batches += 1

    assert out is not None
    return out, timings
