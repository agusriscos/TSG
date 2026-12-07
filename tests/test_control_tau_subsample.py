"""Unit tests for the sampling-stride helpers."""

from __future__ import annotations

import numpy as np

from tsg.audit.control_tau_subsample import (
    average_mutual_information,
    first_ami_minimum,
    lags_for_system,
    stride_series,
)


def test_stride_keeps_every_tau_th_sample_and_length() -> None:
    values = np.arange(30, dtype=float)
    retained = stride_series(values, 3, 10)
    assert retained.tolist() == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]


def test_first_ami_minimum_finds_the_turn() -> None:
    curve = np.array([5.0, 4.0, 3.0, 3.5, 4.0])
    assert first_ami_minimum(curve) == 3


def test_rossler_grid_includes_20_and_the_ami_lag() -> None:
    assert lags_for_system("rossler", 37) == (1, 5, 10, 20, 37)
    assert lags_for_system("lorenz", 10) == (1, 5, 10)


def test_mutual_information_of_a_constant_lag_is_finite() -> None:
    rng = np.random.default_rng(0)
    series = np.sin(np.linspace(0.0, 12.0, 400)) + 0.01 * rng.normal(size=400)
    value = average_mutual_information(series, 4)
    assert np.isfinite(value)
    assert value > 0.0
