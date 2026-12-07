"""Unit tests for Group-A diagnostics helpers. The full grid is not executed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsg.audit.rq5_groupA_diagnostics import (
    CANONICAL_TOPO_PAIR,
    FIEDLER_TRIPLE,
    IDENTITY_EPS,
    SPECTRAL_2_UNIQUE,
    VARIABLE_TOPO_IDS,
    active_descriptor_types,
)


def test_variable_topo_excludes_connectivity_constants() -> None:
    assert "comp" not in VARIABLE_TOPO_IDS
    assert "lcc" not in VARIABLE_TOPO_IDS
    assert len(VARIABLE_TOPO_IDS) == 8
    assert CANONICAL_TOPO_PAIR == ("c_avg", "h_pk")
    assert SPECTRAL_2_UNIQUE == ("lambda2_g", "lambda_max")
    assert set(FIEDLER_TRIPLE) == {"lambda2_g", "lambda2_lcc", "lambda2_tilde"}


def test_active_descriptor_types_are_label_free() -> None:
    columns = [
        "visibility__NVG__c_avg",
        "visibility__NVG__e_glob",
        "visibility__NVG__lambda2_g",
        "transition__STN__c_avg",
        "proximity__RN__c_avg",
    ]
    assert active_descriptor_types(columns, ("NVG", "STN"), VARIABLE_TOPO_IDS) == [
        "c_avg",
        "e_glob",
    ]


def test_identity_eps_is_the_disconnect_threshold() -> None:
    assert IDENTITY_EPS == 1e-12
    assert np.nextafter(0.0, 1.0) < IDENTITY_EPS
