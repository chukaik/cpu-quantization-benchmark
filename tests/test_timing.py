import itertools

import pytest

from qbench.timing import summarise, time_fn


def test_summarise_known_numbers():
    # 1..10: median = (5 + 6) / 2 = 5.5, mean = 5.5,
    # p95 by linear interpolation: rank 0.95 * (10 - 1) = 8.55 -> 9 + 0.55 * (10 - 9) = 9.55
    r = summarise(list(range(1, 11)))
    assert r.median == pytest.approx(5.5)
    assert r.mean == pytest.approx(5.5)
    assert r.p95 == pytest.approx(9.55)


def test_summarise_order_does_not_matter():
    a, b = summarise([3.0, 1.0, 2.0]), summarise([1.0, 2.0, 3.0])
    assert (a.median, a.p95, a.mean) == (b.median, b.p95, b.mean)


def test_summarise_tail_moves_p95_not_median():
    # 99 fast runs and one slow outlier: the median ignores it, the mean and p95 do not.
    times = [0.010] * 99 + [1.0]
    r = summarise(times)
    assert r.median == pytest.approx(0.010)
    assert r.mean == pytest.approx((0.010 * 99 + 1.0) / 100)
    assert r.p95 == pytest.approx(0.010)
    # With six slow runs out of 100, the 95th percentile lands in the slow tail.
    r = summarise([0.010] * 94 + [1.0] * 6)
    assert r.median == pytest.approx(0.010)
    assert r.p95 == pytest.approx(1.0)


def test_summarise_single_value():
    r = summarise([0.5])
    assert (r.median, r.p95, r.mean) == (0.5, 0.5, 0.5)


def test_summarise_empty_raises():
    with pytest.raises(ValueError):
        summarise([])


def test_time_fn_counts_warmup_and_timed_calls():
    calls = []
    r = time_fn(lambda: calls.append(1), warmup=10, runs=100)
    assert len(calls) == 110
    assert len(r.times) == 100
    assert all(t >= 0 for t in r.times)


def test_time_fn_uses_clock_and_excludes_warmup():
    # A fake clock that advances by 1, 2, 3, ... on successive reads, so each
    # timed run's duration is known. Warm-up runs must not read the clock.
    ticks = itertools.accumulate(itertools.count(1))  # 1, 3, 6, 10, 15, ...
    r = time_fn(lambda: None, warmup=5, runs=3, clock=lambda: float(next(ticks)))
    # Reads: (1, 3) -> 2, (6, 10) -> 4, (15, 21) -> 6
    assert r.times == (2.0, 4.0, 6.0)
    assert r.median == 4.0


@pytest.mark.parametrize("warmup, runs", [(-1, 10), (0, 0)])
def test_time_fn_rejects_bad_counts(warmup, runs):
    with pytest.raises(ValueError):
        time_fn(lambda: None, warmup=warmup, runs=runs)
