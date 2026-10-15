"""Process pool for the multi-worker CPU runs (the strong scaling experiment).

The parent process reads the field and cuts it into uint8 tiles. The tiles are split into
one contiguous chunk per worker, each worker runs its chunk through its own copy of the
model, and the parent stitches the results. Sending tiles to workers and results back goes
through pickling, which is a real cost of the process-pool approach and is deliberately
included in t_process for multi-worker runs.

Each worker builds and warms up its own model once, in the initializer, so the model is
never pickled and no one-time cost lands in a timed run.
Workers use `threads` PyTorch threads each (default 1). The parent also exports
OMP_NUM_THREADS so that libraries which read it at import time agree. With 24 workers and
24 cores, anything above 1 thread per worker oversubscribes the node and ruins the curve.

We always use the "spawn" start method: it is the default on macOS, and on Linux forking a
process that already initialized PyTorch threads can deadlock.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .model import get_model
from .process import ProcessTimings, resolve_device, run_tiles, set_threads, warm_up

_model = None  # one model per worker process, set by _init_worker


def _init_worker(weights: str, seed: int, threads: int, model_config: dict, batch_size: int, tile_size: int, warmup_batches: int) -> None:
    """Runs once in every worker: fix the thread count, build the model, warm it up."""
    global _model
    set_threads(threads)
    _model = get_model(weights, seed, **model_config)
    if warmup_batches > 0:
        warm_up(_model, resolve_device("cpu"), batch_size, tile_size, warmup_batches)


def _process_chunk(tiles: np.ndarray, batch_size: int) -> np.ndarray:
    assert _model is not None, "worker was not initialized"
    preds, _ = run_tiles(_model, tiles, resolve_device("cpu"), batch_size)
    return preds


def _ping() -> int:
    return os.getpid()


class TilePool:
    """A process pool that predicts tiles. Create once, reuse for every trial, then close."""

    def __init__(
        self,
        workers: int,
        weights: str,
        seed: int,
        threads: int,
        model_config: dict,
        batch_size: int,
        tile_size: int,
        warmup_batches: int = 3,
    ) -> None:
        if workers < 2:
            raise ValueError("TilePool is for 2 or more workers; use run_tiles directly for one")
        if workers * threads > (os.cpu_count() or workers * threads):
            print(f"warning: {workers} workers x {threads} threads oversubscribes {os.cpu_count()} cpus")
        os.environ["OMP_NUM_THREADS"] = str(threads)
        self.workers = workers
        self.executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(weights, seed, threads, model_config, batch_size, tile_size, warmup_batches),
        )

    def start(self) -> None:
        """Spawn every worker now (the executor would otherwise do it lazily inside a timed run)."""
        futures = [self.executor.submit(_ping) for _ in range(self.workers)]
        for future in futures:
            future.result()

    def run(self, tiles: np.ndarray, batch_size: int) -> tuple[np.ndarray, ProcessTimings]:
        """Predict all tiles across the workers. t_process is the wall time of the whole map."""
        chunks = [c for c in np.array_split(tiles, self.workers) if len(c)]
        t0 = time.perf_counter()
        results = list(self.executor.map(_process_chunk, chunks, [batch_size] * len(chunks)))
        elapsed = time.perf_counter() - t0
        preds = np.concatenate(results, axis=0)
        return preds, ProcessTimings(t_process=elapsed, n_batches=len(chunks))

    def close(self) -> None:
        self.executor.shutdown(wait=True)
