"""
The reported throughput must count whole days of elapsed time.

``print_runtime_information`` used ``timedelta.seconds``, which is the
seconds *within* the day (0-86399), so every complete day of a run was
silently dropped and the printed "Daily execution rate" came out inflated
by elapsed / (elapsed % 86400).  A 43.3 h benchmark that really ran at
309 ns/day was reported at 693 ns/day.
"""
import datetime

import openmm.unit as unit
import pytest

from gamd.runners import print_runtime_information


DT = 0.002 * unit.picoseconds


def rate_for(elapsed, steps=279000000):
    """ns/day reported for ``steps`` steps taken over ``elapsed``."""
    start = datetime.datetime.now() - elapsed
    rate = print_runtime_information(start, DT, steps, 0)
    return rate.value_in_unit(unit.nanoseconds)


@pytest.mark.parametrize("hours", [0.5, 5.0, 23.9])
def test_sub_day_runs_are_unchanged(hours):
    """Under a day, .seconds and .total_seconds() agree."""
    elapsed = datetime.timedelta(hours=hours)
    expected = 279000000 * 0.002 / 1000 / (hours / 24.0)
    assert rate_for(elapsed) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("hours", [24.1, 43.3, 56.1, 67.1, 150.0])
def test_multi_day_runs_count_whole_days(hours):
    """Over a day, the whole days must not be discarded."""
    elapsed = datetime.timedelta(hours=hours)
    expected = 279000000 * 0.002 / 1000 / (hours / 24.0)
    assert rate_for(elapsed) == pytest.approx(expected, rel=1e-3)


def test_the_old_bug_would_have_inflated_a_43_hour_run():
    """Guards the specific regression: 43.3 h at 558 ns.

    558 ns over 43.3 h is 309 ns/day.  The old code kept only the 19.3 h
    remainder and reported 693.
    """
    hours = 43.3
    steps = 279000000  # 558 ns at 2 fs
    reported = rate_for(datetime.timedelta(hours=hours), steps)
    assert reported == pytest.approx(309.0, rel=0.01)

    inflation = (hours * 3600) / ((hours * 3600) % 86400)
    assert reported * inflation == pytest.approx(693.0, rel=0.01)


def test_a_clock_that_goes_backwards_gives_no_rate():
    """The non-positive branch must not report a negative throughput.

    A wall clock adjusted backwards mid-run makes the elapsed time
    negative; report nothing rather than a negative rate.
    """
    start = datetime.datetime.now() + datetime.timedelta(hours=1)
    rate = print_runtime_information(start, DT, 1000, 0)
    assert rate.value_in_unit(unit.nanoseconds) == 0
