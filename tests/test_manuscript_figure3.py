"""Figure 3: cached frontiers, attribution labels, and a vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

from tsg.audit.manuscript_figure3 import (
    ManuscriptFigure3,
    family_delta_f1,
    load_figure3_data,
    spearman_decoupling,
)
from tsg.audit.publication_labels import family_label

_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "fbm_persistent",
    "fbm_antipersistent",
    "regime_switching",
    "logistic_weak",
    "nvg_c",
    "visibility__",
    "random_forest",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def _axis_with_xlabel(fig: plt.Figure, fragment: str) -> plt.Axes:
    for axis in fig.axes:
        if fragment in axis.get_xlabel():
            return axis
    raise AssertionError(fragment)


def test_figure3_cache_matches_section_41_and_labels() -> None:
    data = load_figure3_data()
    fig = ManuscriptFigure3(data).build()
    try:
        blob = _blob(fig)
        for family in ("visibility", "proximity", "transition", "similarity"):
            assert family_label(family) in blob
        assert "(a)" in blob and "(b)" in blob
        assert "Pairwise Silhouette (clean panel)" in blob
        assert "Binary Macro-F1 (RF, primary cell)" in blob
        assert "Fisher" not in blob
        assert "Sec. 4.1" not in blob
        assert "Spearman" in blob
        assert "Random Forest" in blob
        assert "Logistic Regression" in blob
        assert r"\Delta\mathrm{F1}" in blob
        assert "Full = 0.947" in blob
        assert "Full = 0.793" in blob
        assert "+0.028" in blob and "+0.041" in blob
        assert "+0.025" in blob and "+0.050" in blob
        assert r"\bar{C}" in blob
        assert r"r_{k}" in blob
        assert r"\|\beta\|_2" in blob
        for token in _FORBIDDEN:
            assert token not in blob
        assert fig.get_suptitle() in {"", None}
        gini_axis = _axis_with_xlabel(fig, "Gini")
        gini_labels = " ".join(tick.get_text() for tick in gini_axis.get_yticklabels())
        assert r"\mathrm{NVG}\,\bar{C}" in gini_labels
        assert r"\mathrm{NVG}\,r_{k}" in gini_labels
        assert r"\mathrm{RN}\,\bar{C}" in gini_labels
        assert "Correlation" not in gini_labels
        assert "Segment" not in gini_labels
        beta_axis = _axis_with_xlabel(fig, "beta")
        beta_labels = " ".join(tick.get_text() for tick in beta_axis.get_yticklabels())
        assert "Correlation" in beta_labels
        assert "Segment" in beta_labels
        assert len(gini_axis.get_yticklabels()) == 15
        assert len(beta_axis.get_yticklabels()) == 15
    finally:
        plt.close(fig)


def test_figure3_text_stays_inside_the_canvas() -> None:
    fig = ManuscriptFigure3(load_figure3_data()).build()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        width_px, height_px = fig.get_size_inches() * fig.dpi
        boxes: list[tuple[str, Bbox]] = []
        for text in fig.findobj(plt.Text):
            content = text.get_text().strip()
            if not content:
                continue
            extent = text.get_window_extent(renderer)
            if not (
                np.isfinite(extent.x0)
                and np.isfinite(extent.x1)
                and np.isfinite(extent.y0)
                and np.isfinite(extent.y1)
            ):
                continue
            if extent.width <= 0.0 or extent.height <= 0.0:
                continue
            boxes.append((content, extent))
            assert extent.x0 > -1.0, content
            assert extent.y0 > -1.0, content
            assert extent.x1 < width_px + 1.0, content
            assert extent.y1 < height_px + 1.0, content
        overlaps: list[tuple[str, str]] = []
        for index, (left, left_box) in enumerate(boxes):
            for right, right_box in boxes[index + 1 :]:
                intersection = Bbox.intersection(left_box, right_box)
                if intersection is None:
                    continue
                if intersection.width > 3.0 and intersection.height > 2.5:
                    overlaps.append((left, right))
        assert overlaps == [], overlaps[:8]
    finally:
        plt.close(fig)


def test_figure3_delta_matches_table4_and_spearman_is_defined() -> None:
    data = load_figure3_data()
    deltas = family_delta_f1(data)
    assert deltas[("arma_correlated__lorenz", "similarity")] == 0.028
    assert deltas[("fbm_persistent__brownian", "proximity")] == 0.041
    assert deltas[("fbm_persistent__brownian", "visibility")] == 0.025
    assert deltas[("regime_switching__quasiperiodic", "visibility")] == 0.050
    assert deltas[("regime_switching__quasiperiodic", "transition")] == -0.236
    positive = {key for key, value in deltas.items() if value > 0.0}
    assert positive == {
        ("arma_correlated__lorenz", "similarity"),
        ("fbm_persistent__brownian", "proximity"),
        ("fbm_persistent__brownian", "visibility"),
        ("regime_switching__quasiperiodic", "visibility"),
    }
    rho, p_value = spearman_decoupling(data)
    assert -1.0 <= rho <= 1.0
    assert 0.0 <= p_value <= 1.0


def test_figure3_pdf_keeps_vector_text(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_3.pdf"
    ManuscriptFigure3(load_figure3_data()).save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 480.0
    assert 0.95 <= width / height <= 1.35
