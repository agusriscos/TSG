"""Figure S1: same PCA as Figure 2(a), macro-group companion, no duplicate compass."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

from tsg.audit.manuscript_figure_s1 import (
    ManuscriptFigureS1,
    assert_figure_s1_traceability,
    load_figure_s1_data,
)
from tsg.audit.publication_labels import regime_label

_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "fbm_persistent",
    "fbm_antipersistent",
    "regime_switching",
    "logistic_weak",
    "structured_other",
    "chaotic_flows",
    "Global Silhouette",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_figure_s1_matrix_variance_and_silhouettes() -> None:
    data = load_figure_s1_data()
    assert data.matrix_shape == (240, 105)
    assert len(data.embedding) == 240
    assert f"{100.0 * data.explained[0]:.1f}" == "32.5"
    assert f"{100.0 * data.explained[1]:.1f}" == "17.8"
    assert f"{data.silhouette_regimes:.2f}" == "0.25"
    assert f"{data.silhouette_macro:.2f}" == "0.08"
    assert data.silhouette_macro != data.silhouette_regimes
    assert_figure_s1_traceability(data)


def test_figure_s1_panels_are_complementary_and_labeled() -> None:
    data = load_figure_s1_data()
    fig = ManuscriptFigureS1(data).build()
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
        assert "PC1 (32.5% var.)" in blob
        assert "PC2 (17.8% var.)" in blob
        assert "Macro-group\nSilhouette = 0.08" in blob
        assert "Global Silhouette" not in blob
        assert "Stochastic" in blob
        assert "Chaotic flows" in blob
        assert "Discrete maps" in blob
        assert "Structured" in blob
        for regime in (
            "fbm_antipersistent",
            "brownian",
            "fbm_persistent",
            "arma_correlated",
            "quasiperiodic",
            "lorenz",
            "rossler",
            "regime_switching",
        ):
            assert regime_label(regime) in blob
        for token in _FORBIDDEN:
            assert token not in blob
        assert plt.rcParams["pdf.fonttype"] == 42
        assert plt.rcParams["ps.fonttype"] == 42
        scatters = [axis for axis in fig.axes if axis.get_xlabel().startswith("PC1")]
        assert len(scatters) == 2
        group, zoom = scatters
        assert len([patch for patch in group.patches if isinstance(patch, Ellipse)]) == 4
        assert len([patch for patch in group.patches if isinstance(patch, Rectangle)]) == 1
        assert len([patch for patch in zoom.patches if isinstance(patch, Ellipse)]) == 7
        assert not any(isinstance(patch, Rectangle) for patch in zoom.patches)
        # Figure 2(a) carries the loading compass. This companion does not.
        assert "PC loadings" not in blob
        assert group.child_axes == []
        assert zoom.child_axes == []
    finally:
        plt.close(fig)
