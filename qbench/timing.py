"""A small timing helper: warm-up runs, then timed runs, then summary statistics."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class TimingResult:
    """Summary of timed runs. All times are in seconds."""

    median: float
    p95: float
    mean: float
    times: tuple[float, ...]


def summarise(times: Sequence[float]) -> TimingResult:
    """Return the median, 95th percentile and mean of a list of times.

    The percentile uses linear interpolation between the closest ranks
    (NumPy's default method), so the 95th percentile of 1, 2, ..., 10 is 9.55.
    """
    if len(times) == 0:
        raise ValueError("need at least one time")
    arr = np.asarray(times, dtype=float)
    return TimingResult(
        median=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
        mean=float(arr.mean()),
        times=tuple(float(t) for t in arr),
    )


def time_fn(
    fn: Callable[[], object],
    warmup: int = 10,
    runs: int = 100,
    clock: Callable[[], float] = time.perf_counter,
) -> TimingResult:
    """Call ``fn`` ``warmup`` times untimed, then ``runs`` times timed.

    ``clock`` defaults to ``time.perf_counter``; tests can pass a fake clock.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if runs < 1:
        raise ValueError("runs must be >= 1")

    for _ in range(warmup):
        fn()

    times = []
    for _ in range(runs):
        start = clock()
        fn()
        times.append(clock() - start)
    return summarise(times)
