"""Unit tests for the timing-split percentages."""

from __future__ import annotations

from tsg.audit.control_timing_split import split_percent


def test_percentages_sum_to_100() -> None:
    build, descriptors = split_percent(25.0, 75.0)
    assert abs(build - 25.0) < 1e-12
    assert abs(descriptors - 75.0) < 1e-12
    assert abs(build + descriptors - 100.0) < 1e-12
