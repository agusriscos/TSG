"""Unit tests for the 27-state atom summary. The ECOS sweep is not run here."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsg.audit.control_broja_27state import apply_atom_holm, summarize_family_draws
from tsg.audit.rq2_broja_controls import PERMUTATION_BASE_SEED, permutation_seed


def test_permutation_stream_matches_diagnose_27_state() -> None:
    assert permutation_seed(PERMUTATION_BASE_SEED, 2, 10) == permutation_seed(91_337_421, 2, 10)


def test_right_tailed_summary_and_holm_across_families() -> None:
    observed = {
        "mi_joint": 0.4,
        "redundancy": 0.1,
        "unique_i": 0.2,
        "unique_j": 0.05,
        "synergy": 0.05,
    }
    null = {
        name: np.full(100, 0.01) for name in observed
    }
    null["unique_i"] = np.linspace(0.0, 0.5, 100)
    rows = summarize_family_draws(observed, null)
    unique = next(row for row in rows if row["atom"] == "unique_i")
    assert unique["a_obs"] == 0.2
    assert 0.0 < unique["p_right"] < 1.0
    frame = pd.DataFrame(rows)
    frame["family"] = "visibility"
    other = frame.copy()
    other["family"] = "transition"
    other.loc[other["atom"] == "unique_i", "p_right"] = 0.9
    adjusted = apply_atom_holm(pd.concat([frame, other], ignore_index=True))
    visibility = adjusted.loc[
        (adjusted["family"] == "visibility") & (adjusted["atom"] == "unique_i"),
        "p_holm",
    ].iloc[0]
    assert float(visibility) <= 1.0
