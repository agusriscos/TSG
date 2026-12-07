"""Figure S2: clean-panel Fisher, Silhouette, and degree-cohesion profiles."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch

from tsg.audit.manuscript_figure3 import _PAIR_MARKERS, _PAIRS, load_figure3_data
from tsg.audit.manuscript_figure_s2 import (
    ManuscriptFigureS2,
    _DESCRIPTORS,
    _REGIMES,
    _VIEWS,
    load_figure_s2_data,
)
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import regime_label

_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "fbm_persistent",
    "fbm_antipersistent",
    "regime_switching",
    "logistic_weak",
    "visibility__",
    "random_forest",
    "nvg_c",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_figure_s2_matches_figure3_geometry_and_clean_panel() -> None:
    data = load_figure_s2_data()
    figure3 = load_figure3_data()
    assert data.n_steps == 1500
    assert data.n_realizations == 30
    assert len(data.geometry) == 25
    assert len(data.samples) == 9 * 4
    observed = {(row.pair, row.view): (row.silhouette, row.fisher_ratio) for row in data.geometry}
    expected = {
        (row.pair, row.view): (row.silhouette, row.fisher_ratio) for row in figure3.geometry
    }
    assert observed.keys() == expected.keys()
    for key, (silhouette, fisher) in expected.items():
        got_s, got_f = observed[key]
        assert got_s == silhouette
        assert got_f == fisher
        assert np.isfinite(got_s) and np.isfinite(got_f) and fisher > 0.0
    assert abs(data.spearman_rho - 0.9173) < 1e-3
    assert data.spearman_p < 1e-7
    for sample in data.samples:
        assert len(sample.values) == 30
        assert np.isfinite(sample.values).all()
    arma = next(
        sample.values
        for sample in data.samples
        if sample.regime == "arma_correlated" and sample.descriptor == "cv_k"
    )
    assert round(float(np.median(arma)), 4) == 0.3457


def test_figure_s2_panels_labels_and_encodings() -> None:
    data = load_figure_s2_data()
    fig = ManuscriptFigureS2(data).build()
    try:
        blob = _blob(fig)
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            assert axis.get_title() == ""
        letters = [text.get_text() for text in fig.texts]
        assert letters.count("(a)") == 1
        assert letters.count("(b)") == 1
        for text in fig.texts:
            if text.get_text() in {"(a)", "(b)"}:
                assert text.get_fontweight() == "bold"
        assert "Pairwise Silhouette" in blob
        assert "Pairwise Fisher ratio (log scale)" in blob
        assert r"$\mathrm{CV}_{k}$" in blob
        assert r"$H_{k}$ (nats)" in blob
        assert r"$\gamma_{k}$" in blob
        assert r"$\bar{C}$" in blob
        for pair in _PAIRS:
            left, right = pair.split("__", 1)
            assert regime_label(left) in blob
            assert regime_label(right) in blob
        for regime in _REGIMES:
            assert regime_label(regime) in blob
        for token in _FORBIDDEN:
            assert token not in blob
        assert "Macro-F1" not in blob
        assert plt.rcParams["pdf.fonttype"] == 42
        assert plt.rcParams["ps.fonttype"] == 42

        silhouette, fisher = [
            axis for axis in fig.axes if axis.get_xlabel().startswith("Pairwise")
        ]
        assert silhouette.get_xlabel() == "Pairwise Silhouette"
        assert fisher.get_xlabel() == "Pairwise Fisher ratio (log scale)"
        assert fisher.get_xscale() == "log"
        assert len(silhouette.collections) == 25
        assert len(fisher.collections) == 25
        markers = {_marker_key(collection) for collection in silhouette.collections}
        assert len(markers) == 5
        assert set(_PAIR_MARKERS) == set(_PAIRS)
        colors = {
            tuple(np.round(collection.get_facecolor()[0][:3], 5))
            for collection in silhouette.collections
        }
        expected_colors = {
            tuple(
                np.round(matplotlib_color(FAMILY_COLORS[view] if view != "full" else "#222222"), 5)
            )
            for view in _VIEWS
        }
        assert colors == expected_colors

        boxes = [axis for axis in fig.axes if axis.get_xlabel().startswith("$")]
        assert len(boxes) == len(_DESCRIPTORS)
        for axis in boxes:
            assert len(axis.patches) == 9
            assert all(isinstance(patch, PathPatch) for patch in axis.patches)
    finally:
        plt.close(fig)


def matplotlib_color(hex_color: str) -> np.ndarray:
    return np.asarray(plt.matplotlib.colors.to_rgb(hex_color), dtype=float)


def _marker_key(collection: plt.Collection) -> tuple:
    path = collection.get_paths()[0]
    vertices = tuple(np.round(path.vertices, 5).ravel().tolist())
    codes = tuple(path.codes.tolist()) if path.codes is not None else ()
    return vertices, codes
