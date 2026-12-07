"""Unit tests for the paired OOF bootstrap helpers."""

from __future__ import annotations

import numpy as np
import pytest

from tsg.audit.control_oof_bootstrap import (
    _metric,
    assert_primary_full_scores,
    stratified_resample_indices,
)


def test_primary_assert_accepts_the_published_full_scores() -> None:
    assert_primary_full_scores(0.9294492544, 0.9306084656)


def test_primary_assert_rejects_the_clean_ceiling() -> None:
    with pytest.raises(AssertionError, match="20 dB"):
        assert_primary_full_scores(1.0, 0.9306084656)


def test_neg_logloss_reads_probability_columns_in_lexicographic_order() -> None:
    regimes = ("b", "a")
    labels = np.array(["a", "b"])
    proba = np.array([[0.1, 0.9], [0.9, 0.1]])
    value = _metric(
        labels,
        np.array(["a", "b"]),
        proba,
        np.arange(2),
        regimes,
        "neg_logloss",
    )
    assert abs(value - np.log(0.9)) < 1e-6


def test_stratified_resample_keeps_every_regime_and_is_shared() -> None:
    regimes = ("a", "b", "c")
    labels = np.repeat(np.array(regimes), 20)
    rng = np.random.default_rng(42)
    draw = stratified_resample_indices(labels, regimes, rng)
    assert draw.size == 60
    for regime in regimes:
        chosen = labels[draw][labels[draw] == regime]
        assert chosen.size == 20
        assert set(chosen.tolist()) == {regime}
    again = stratified_resample_indices(labels, regimes, np.random.default_rng(42))
    assert np.array_equal(draw, again)
