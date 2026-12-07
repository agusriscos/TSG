"""Algebra and reproduction lock for the RQ2 BROJA controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tsg.audit.o_information_bootstrap import holm_adjust
from tsg.audit.rq1_pipeline import features_frame_from_npz
from tsg.audit.rq2_broja_controls import (
    LOCK_ATOL_BITS,
    apply_block_holm,
    plug_in_synergy_bias_bits,
    reproduction_lock,
    right_tailed_pvalue,
    synergy_fraction,
)

_ROOT = Path(__file__).resolve().parents[1]
_CLEAN = (
    _ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "reports"
    / "phase2_information"
    / "data"
    / "features_clean.npz"
)
_TABLES = _ROOT / "outputs" / "n1500_snr20_bundle" / "paper_bundle" / "tables"


def test_plug_in_synergy_bias_is_about_0_072_bits_at_n40() -> None:
    bias = plug_in_synergy_bias_bits(40)
    assert abs(bias - 0.07213475204444818) < 1e-12
    assert abs(plug_in_synergy_bias_bits(120) - bias / 3.0) < 1e-12


def test_synergy_fraction_guards_a_zero_joint() -> None:
    assert np.isnan(synergy_fraction(0.2, 0.0))
    assert np.isnan(synergy_fraction(0.2, -1e-15))
    assert abs(synergy_fraction(0.2, 0.5) - 0.4) < 1e-12


def test_right_tailed_pvalue_uses_the_add_one_convention() -> None:
    null = np.array([0.1, 0.2, 0.3, 0.4])
    assert abs(right_tailed_pvalue(0.4, null) - 2.0 / 5.0) < 1e-12
    assert abs(right_tailed_pvalue(0.5, null) - 1.0 / 5.0) < 1e-12
    assert np.isnan(right_tailed_pvalue(0.2, np.array([np.nan, np.nan])))


def test_holm_is_applied_inside_each_block_and_atom() -> None:
    frame = pd.DataFrame(
        {
            "replica": ["R20", "R20", "R20", "R20"],
            "block": ["global", "global", "one_vs_rest", "one_vs_rest"],
            "atom": ["mi_joint", "mi_joint", "synergy", "synergy"],
            "p_right": [0.01, 0.02, 0.01, 0.40],
        }
    )
    adjusted = apply_block_holm(frame)
    global_p = adjusted.loc[adjusted["block"] == "global", "p_holm"].tolist()
    assert global_p == holm_adjust([0.01, 0.02])
    rest_p = adjusted.loc[adjusted["block"] == "one_vs_rest", "p_holm"].tolist()
    assert rest_p == holm_adjust([0.01, 0.40])


def test_reproduction_lock_matches_table_s4() -> None:
    features, labels = features_frame_from_npz(_CLEAN)
    published_pairs = pd.read_csv(_TABLES / "b1_pid_broja.csv")
    published_rest = pd.read_csv(_TABLES / "b1_pid_one_vs_rest.csv")
    lock = reproduction_lock(
        features,
        labels,
        published_pairs,
        published_rest,
        atol=LOCK_ATOL_BITS,
    )
    assert len(lock) == 34 * 5
    assert float(lock["abs_error"].max()) <= LOCK_ATOL_BITS
