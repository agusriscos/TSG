"""Publication labels and the sanitized regime-fingerprint heatmap."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsg.audit.config import AuditConfig
from tsg.audit.plotting import _render_regime_fingerprint, regime_fingerprint_frame
from tsg.audit.publication_labels import (
    DESCRIPTOR_MATHTEXT,
    DESCRIPTOR_PUBLICATION_ORDER,
    DESCRIPTOR_PUBLICATION_SYMBOLS,
    FAMILY_BASE_METHODS,
    FAMILY_PUBLICATION_LABELS,
    METHOD_PUBLICATION_ORDER,
    REGIME_PUBLICATION_LABELS,
    REGIME_PUBLICATION_ORDER,
    feature_axis_label,
    ordered_feature_names,
    pair_axis_label,
)
from tsg.descriptors.base import DESCRIPTOR_IDS
from tsg.graphs.registry import METHOD_IDS


def test_table1_regime_labels_and_order() -> None:
    assert REGIME_PUBLICATION_ORDER == (
        "white_noise",
        "fbm_antipersistent",
        "brownian",
        "fbm_persistent",
        "arma_correlated",
        "quasiperiodic",
        "lorenz",
        "rossler",
        "henon",
        "logistic_weak",
        "logistic",
        "regime_switching",
    )
    assert REGIME_PUBLICATION_LABELS["white_noise"] == "White noise"
    assert REGIME_PUBLICATION_LABELS["fbm_antipersistent"] == "Antipersistent fBm"
    assert REGIME_PUBLICATION_LABELS["brownian"] == "Brownian motion"
    assert REGIME_PUBLICATION_LABELS["fbm_persistent"] == "Persistent fBm"
    assert REGIME_PUBLICATION_LABELS["arma_correlated"] == "Correlated ARMA"
    assert REGIME_PUBLICATION_LABELS["quasiperiodic"] == "Quasiperiodic"
    assert REGIME_PUBLICATION_LABELS["lorenz"] == "Lorenz flow"
    assert REGIME_PUBLICATION_LABELS["rossler"] == "Rössler flow"
    assert REGIME_PUBLICATION_LABELS["henon"] == "Hénon map"
    assert REGIME_PUBLICATION_LABELS["logistic_weak"] == "Weak logistic map"
    assert REGIME_PUBLICATION_LABELS["logistic"] == "Full logistic map"
    assert REGIME_PUBLICATION_LABELS["regime_switching"] == "Regime switching"
    assert set(REGIME_PUBLICATION_LABELS) == set(REGIME_PUBLICATION_ORDER)


def test_method_family_and_descriptor_symbols() -> None:
    assert METHOD_PUBLICATION_ORDER == (
        "NVG",
        "HVG",
        "RN",
        "kNN",
        "STN",
        "OPN",
        "Correlation",
        "Segment",
    )
    assert METHOD_PUBLICATION_ORDER == METHOD_IDS
    assert FAMILY_PUBLICATION_LABELS == {
        "visibility": "Visibility",
        "proximity": "Proximity",
        "transition": "Transition",
        "similarity": "Similarity",
    }
    assert tuple(DESCRIPTOR_PUBLICATION_SYMBOLS) == DESCRIPTOR_IDS
    assert DESCRIPTOR_PUBLICATION_ORDER == DESCRIPTOR_IDS
    assert list(DESCRIPTOR_PUBLICATION_SYMBOLS.values()) == [
        "Nc",
        "sLCC",
        "C",
        "Eglob",
        "rk",
        "CVk",
        "Hk",
        "γk",
        "LLCC",
        "DLCC",
        "λ2",
        "λ2(LCC)",
        "λ̃2",
        "λmax",
        "Idir",
        "ρself",
    ]
    assert sum(len(methods) for methods in FAMILY_BASE_METHODS.values()) == 8


def test_feature_axis_labels_use_table3_mathtext() -> None:
    assert tuple(DESCRIPTOR_MATHTEXT) == DESCRIPTOR_IDS
    assert feature_axis_label("visibility__NVG__c_avg") == r"$\mathrm{NVG}\,\bar{C}$"
    assert feature_axis_label("visibility__NVG__assortativity_r") == r"$\mathrm{NVG}\,r_{k}$"
    assert feature_axis_label("proximity__RN__c_avg") == r"$\mathrm{RN}\,\bar{C}$"
    assert "arma_correlated" not in pair_axis_label("arma_correlated__lorenz")
    assert pair_axis_label("arma_correlated__lorenz") == "Correlated ARMA\nvs Lorenz flow"
    assert pair_axis_label("fbm_persistent__brownian") == (
        "Persistent fBm\nvs Brownian motion"
    )
    assert pair_axis_label("regime_switching__quasiperiodic") == (
        "Regime switching\nvs Quasiperiodic"
    )


def test_ordered_feature_names_groups_families() -> None:
    columns = [
        "similarity__Segment__c_avg",
        "visibility__HVG__comp",
        "visibility__NVG__lcc",
        "proximity__RN__e_glob",
        "ignored_extra",
    ]
    ordered = ordered_feature_names(columns)
    assert ordered == [
        "visibility__NVG__lcc",
        "visibility__HVG__comp",
        "proximity__RN__e_glob",
        "similarity__Segment__c_avg",
        "ignored_extra",
    ]


def _synthetic_records() -> tuple[list[dict], AuditConfig]:
    regimes = ("white_noise", "lorenz", "logistic")
    methods = ("NVG", "HVG")
    records: list[dict] = []
    for regime_index, regime in enumerate(regimes):
        for realization in range(4):
            data = np.zeros((len(DESCRIPTOR_IDS), len(methods)), dtype=float)
            for desc_index, desc in enumerate(DESCRIPTOR_IDS):
                if desc in {"i_dir", "self_loop_ratio"}:
                    data[desc_index, :] = 0.0
                else:
                    data[desc_index, 0] = regime_index + 0.01 * realization
                    data[desc_index, 1] = 3.0 + regime_index
            records.append(
                {
                    "dataset_id": regime,
                    "realization": realization,
                    "matrix": pd.DataFrame(
                        data,
                        index=list(DESCRIPTOR_IDS),
                        columns=list(methods),
                    ),
                }
            )
    config = AuditConfig(
        regimes=regimes,
        methods=methods,
        figure_dpi=120,
        variance_eps=1e-12,
    )
    return records, config


def test_fingerprint_keeps_active_columns_and_zscores() -> None:
    records, config = _synthetic_records()
    frame = regime_fingerprint_frame(records, config)
    # 16 descriptors minus the two constant directional columns, two methods.
    assert frame.shape == (3, 28)
    joined = " ".join(frame.columns)
    assert "i_dir" not in joined
    assert "self_loop_ratio" not in joined
    assert list(frame.index) == ["white_noise", "lorenz", "logistic"]
    assert frame.columns[0] == "visibility__NVG__comp"
    assert frame.columns[14] == "visibility__HVG__comp"
    # Regime means of NVG comp are 0.015, 1.015, 2.015. Sample z-scores are -1, 0, 1.
    np.testing.assert_allclose(
        frame["visibility__NVG__comp"].to_numpy(),
        [-1.0, 0.0, 1.0],
        atol=1e-12,
    )
    # HVG varies across regimes and is constant within a regime, so it stays.
    np.testing.assert_allclose(
        frame["visibility__HVG__c_avg"].to_numpy(),
        [-1.0, 0.0, 1.0],
        atol=1e-12,
    )


def test_fingerprint_figure_uses_publication_labels(tmp_path: Path) -> None:
    records, config = _synthetic_records()
    frame = regime_fingerprint_frame(records, config)
    fig = _render_regime_fingerprint(frame)
    try:
        heatmap = fig.axes[1]
        assert heatmap.get_title() == ""
        assert [tick.get_text() for tick in heatmap.get_xticklabels()] == []
        assert [tick.get_text() for tick in heatmap.get_yticklabels()] == [
            "White noise",
            "Lorenz flow",
            "Full logistic map",
        ]
        texts = [text.get_text() for text in fig.axes[0].texts]
        assert texts == ["Visibility"]
        method_texts = [text.get_text() for text in fig.axes[2].texts]
        assert method_texts == ["NVG", "HVG"]
        colorbar = fig.axes[3]
        assert colorbar.get_ylabel() == "Mean z-score"
        assert fig._suptitle is None
    finally:
        plt.close(fig)

    from tsg.audit.plotting import plot_regime_fingerprints

    png = plot_regime_fingerprints(records, config, tmp_path, lang="en")
    assert png.name == "03_regime_fingerprints_heatmap.png"
    assert png.stat().st_size > 0
    assert png.with_suffix(".pdf").exists()
    assert png.with_suffix(".svg").exists()
