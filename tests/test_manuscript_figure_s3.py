"""Figure S3: family confusion versus clean geometry, and the LR–RF gap."""

from __future__ import annotations

import math
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

_DELTA_TEXT = re.compile(r"^[+-]?\d\.\d{3}$")

from tsg.audit.manuscript_figure3 import _FAMILY_COLUMNS, _PAIR_MARKERS, _PAIRS
from tsg.audit.manuscript_figure_s3 import (
    TABLE4_PANEL_B,
    ManuscriptFigureS3,
    _LR_AUROC,
    _format_delta,
    _gap_norm,
    _text_on_rgba,
    load_figure_s3_data,
)
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import family_label, pair_axis_label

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


def matplotlib_color(hex_color: str) -> np.ndarray:
    return np.asarray(plt.matplotlib.colors.to_rgb(hex_color), dtype=float)


def _marker_key(collection: plt.Collection) -> tuple:
    path = collection.get_paths()[0]
    vertices = tuple(np.round(path.vertices, 5).ravel().tolist())
    codes = tuple(path.codes.tolist()) if path.codes is not None else ()
    return vertices, codes


def test_figure_s3_cache_matches_table4_and_figure_s8() -> None:
    data = load_figure_s3_data()
    assert data.alignment.n_points == 20
    assert round(data.alignment.silhouette_rho, 2) == -0.61
    assert abs(data.alignment.silhouette_rho - (-0.612138)) < 1e-5
    assert abs(data.alignment.silhouette_p - 4.12144e-3) < 1e-7
    assert round(data.alignment.fisher_rho, 2) == -0.60
    assert abs(data.alignment.fisher_p - 5.328492e-3) < 1e-8
    assert len(data.confusion) == 25
    assert len(data.probes) == 25

    cited = {
        ("arma_correlated__lorenz", "transition"): -0.226,
        ("fbm_persistent__brownian", "similarity"): 0.134,
        ("fbm_persistent__brownian", "visibility"): 0.053,
        ("fbm_persistent__brownian", "proximity"): 0.036,
    }
    for key, delta in cited.items():
        probe = next(row for row in data.probes if (row.pair, row.view) == key)
        assert (probe.f1_rf, probe.auroc_rf, probe.f1_lr) == TABLE4_PANEL_B[key]
        assert probe.delta_f1 == delta
        assert probe.auroc_lr == _LR_AUROC[key]

    transition = next(
        row
        for row in data.probes
        if row.pair == "arma_correlated__lorenz" and row.view == "transition"
    )
    assert transition.delta_auroc == round(0.698 - 0.965, 3)
    assert transition.delta_auroc == -0.267

    similarity = next(
        row
        for row in data.confusion
        if row.pair == "fbm_persistent__brownian" and row.view == "similarity"
    )
    assert similarity.recall_a_to_b == 0.35
    assert similarity.recall_b_to_a == 0.30
    assert math.isclose(similarity.confusion_rate, 0.325, abs_tol=1e-12)
    assert round(similarity.silhouette, 3) == 0.126

    arma = next(
        row
        for row in data.confusion
        if row.pair == "arma_correlated__lorenz" and row.view == "transition"
    )
    assert arma.recall_a_to_b == 0.10
    assert arma.recall_b_to_a == 0.05
    assert math.isclose(arma.confusion_rate, 0.075, abs_tol=1e-12)
    assert round(arma.silhouette, 3) == 0.641

    full = next(
        row
        for row in data.confusion
        if row.pair == "fbm_persistent__brownian" and row.view == "full"
    )
    assert full.confusion_rate == 0.20
    family_rates = [row.confusion_rate for row in data.confusion if row.view != "full"]
    assert sum(rate == 0.0 for rate in family_rates) == 7


def test_figure_s3_panels_contrast_and_encodings() -> None:
    data = load_figure_s3_data()
    fig = ManuscriptFigureS3(data).build()
    try:
        blob = _blob(fig)
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            title = axis.get_title()
            assert title == "" or title.startswith(r"$\Delta\mathrm{")
        letters = [text.get_text() for text in fig.texts]
        assert letters.count("(a)") == 1
        assert letters.count("(b)") == 1
        for text in fig.texts:
            if text.get_text() in {"(a)", "(b)"}:
                assert text.get_fontweight() == "bold"
        assert "Pairwise Silhouette (clean panel)" in blob
        assert "Mutual confusion rate (%)" in blob
        assert "Fisher" not in blob
        assert r"$\Delta\mathrm{F1}_{\mathrm{LR}-\mathrm{RF}}$" in blob
        assert r"$\Delta\mathrm{AUROC}_{\mathrm{LR}-\mathrm{RF}}$" in blob
        assert r"$\mathrm{LR}-\mathrm{RF}$" in blob
        assert "Spearman" in blob
        assert "-0.226" in blob
        assert "+0.134" in blob
        assert "+0.053" in blob
        assert "+0.036" in blob
        assert "-0.267" in blob
        for view in _FAMILY_COLUMNS:
            assert family_label(view) in blob
        for pair in _PAIRS:
            assert pair_axis_label(pair) in blob
        for token in _FORBIDDEN:
            assert token not in blob
        assert plt.rcParams["pdf.fonttype"] == 42
        assert plt.rcParams["ps.fonttype"] == 42

        scatter = next(
            axis for axis in fig.axes if axis.get_xlabel().startswith("Pairwise")
        )
        assert scatter.get_xscale() == "linear"
        assert scatter.get_yscale() == "linear"
        assert np.allclose(np.diff(scatter.get_xticks()), 0.2)
        assert np.allclose(np.diff(scatter.get_yticks()), 10.0)
        assert len(scatter.collections) == 20
        markers = {_marker_key(collection) for collection in scatter.collections}
        assert len(markers) == 5
        colors = {
            tuple(np.round(collection.get_facecolor()[0][:3], 5))
            for collection in scatter.collections
        }
        expected = {
            tuple(np.round(matplotlib_color(FAMILY_COLORS[view]), 5))
            for view in _FAMILY_COLUMNS
        }
        assert colors == expected
        assert tuple(np.round(matplotlib_color("#222222"), 5)) not in colors

        heatmaps = [axis for axis in fig.axes if axis.get_title().startswith(r"$\Delta")]
        assert len(heatmaps) == 2
        norm = _gap_norm(data)
        assert isinstance(norm, TwoSlopeNorm)
        assert norm.vcenter == 0.0
        cmap = plt.get_cmap("RdBu")
        annotated = 0
        for axis in heatmaps:
            for patch in axis.patches:
                assert isinstance(patch, Rectangle)
            for text in axis.texts:
                raw = text.get_text()
                if not _DELTA_TEXT.match(raw):
                    continue
                value = 0.0 if raw == "0.000" else float(raw)
                assert raw == _format_delta(value)
                rgba = tuple(cmap(norm(value)))
                assert text.get_color() == _text_on_rgba(rgba)
                annotated += 1
        assert annotated == 40
        assert set(_PAIR_MARKERS) == set(_PAIRS)
    finally:
        plt.close(fig)
