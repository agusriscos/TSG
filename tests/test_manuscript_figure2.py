"""Figure 2: Table 4 numbers, confusion recalls, and a readable PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox

from tsg.audit.manuscript_figure2 import (
    POINT_DRAW_SEED,
    TABLE4_PANEL_A,
    ManuscriptFigure2,
    ManuscriptFigureS8,
    load_figure2_data,
    point_draw_order,
    select_dominant_loadings,
)
from tsg.audit.publication_labels import (
    FAMILY_PUBLICATION_ORDER,
    REGIME_PUBLICATION_ORDER,
    family_label,
    feature_axis_label,
    regime_label,
)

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
    "proximity__",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_figure2_cache_matches_table4_and_section_41() -> None:
    data = load_figure2_data()
    for key, published in TABLE4_PANEL_A.items():
        hit = next(
            row
            for row in data.scores
            if row.view == key[0] and row.model == key[1]
        )
        assert (hit.macro_f1, hit.ci_low, hit.ci_high) == published
    assert round(data.silhouette, 2) == 0.25
    for view, matrix in data.confusion.items():
        percent = matrix.to_numpy(dtype=float) * 100.0
        assert np.allclose(percent.sum(axis=1), 100.0), view
    full = data.confusion["full"]
    assert not np.allclose(full.to_numpy(dtype=float).sum(axis=0) * 100.0, 100.0)
    assert abs(float(full.loc["brownian", "fbm_persistent"]) - 0.20) < 1e-6
    assert abs(float(full.loc["fbm_persistent", "brownian"]) - 0.20) < 1e-6
    assert abs(float(full.loc["arma_correlated", "arma_correlated"]) - 0.75) < 1e-6
    assert abs(float(full.loc["regime_switching", "regime_switching"]) - 0.85) < 1e-6
    assert abs(float(full.loc["lorenz", "lorenz"]) - 1.0) < 1e-6
    assert abs(float(full.loc["lorenz"].sum()) - 1.0) < 1e-6
    assert list(full.index) == list(REGIME_PUBLICATION_ORDER)
    assert set(data.curve["snr"]) == {"inf", "20", "10"}
    assert set(data.curve["n_steps"]) == {250, 500, 750, 1000, 1500}
    leaders = select_dominant_loadings(data.loadings)
    assert len(leaders) == 4
    assert [name.split("__", 1)[0] for name in leaders] == list(FAMILY_PUBLICATION_ORDER)


def _letter_positions(fig: plt.Figure) -> dict[str, tuple[float, float]]:
    found: dict[str, tuple[float, float]] = {}
    for text in fig.texts:
        content = text.get_text()
        if content in {"(a)", "(b)", "(c)", "(d)"}:
            found[content] = text.get_position()
    return found


def test_figure2_uses_publication_labels_and_table_values() -> None:
    fig = ManuscriptFigure2(load_figure2_data()).build()
    try:
        blob = _blob(fig)
        for regime in REGIME_PUBLICATION_ORDER:
            assert regime_label(regime) in blob
        for family in FAMILY_PUBLICATION_ORDER:
            assert family_label(family) in blob
        letters = _letter_positions(fig)
        assert set(letters) == {"(a)", "(b)", "(c)"}
        assert abs(letters["(a)"][0] - letters["(c)"][0]) < 1e-9
        assert abs(letters["(a)"][1] - letters["(b)"][1]) < 1e-9
        pca = next(axis for axis in fig.axes if axis.get_xlabel().startswith("PC1"))
        heat = next(axis for axis in fig.axes if axis.images)
        assert abs(pca.get_position().height - heat.get_position().height) < 1e-9
        assert abs(pca.get_position().y0 - heat.get_position().y0) < 1e-9
        assert abs(pca.get_position().y1 - heat.get_position().y1) < 1e-9
        assert abs(
            (pca.get_position().x0 - letters["(a)"][0])
            - (heat.get_position().x0 - letters["(b)"][0])
        ) < 1e-9
        assert "Global Silhouette = 0.25" in blob
        digits = {
            text.get_text()
            for text in fig.findobj(plt.Text)
            if text.get_text().isdigit()
        }
        assert {"20", "75", "85"} <= digits
        data = load_figure2_data()
        for name in select_dominant_loadings(data.loadings):
            assert feature_axis_label(name) in blob
        for token in _FORBIDDEN:
            assert token not in blob
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            assert axis.get_title() == ""
        assert "PC loadings" in blob
        assert "PC1 (32.5% var.)" in blob
        assert "PC2 (17.8% var.)" in blob
        assert "Reference" in blob
        assert "Primary cell" in blob
        assert "1. White noise" in blob
        assert "12. Regime switching" in blob
        assert "Recall (%)" in blob
        assert "Full · RF" in blob
        assert sum(len(axis.images) for axis in fig.axes) == 1
        heat = next(axis for axis in fig.axes if axis.images)
        assert list(heat.get_xticks()) == list(range(12))
        difficulty = [
            axis
            for axis in fig.axes
            if axis.get_xlabel() == r"Series length $N$"
        ]
        assert len(difficulty) == 3
        for axis in difficulty:
            assert [tick.get_text() for tick in axis.get_xticklabels()] == [
                "250",
                "500",
                "1000",
                "1500",
            ]
            assert len(axis.lines) == 5
            drawn = {
                int(value)
                for line in axis.lines
                for value in np.asarray(line.get_xdata(), dtype=float)
            }
            assert drawn == {250, 500, 750, 1000, 1500}
        _assert_callouts_inside_snr20(fig)
        _assert_pca_layers(fig, data)
    finally:
        plt.close(fig)


def _assert_pca_layers(fig: plt.Figure, data) -> None:
    """Shuffled points and twelve regime centroids, with no zoom inset."""
    pca = next(axis for axis in fig.axes if axis.get_xlabel().startswith("PC1"))
    small: list[tuple[float, float]] = []
    large: list[tuple[float, float]] = []
    centroid_sizes: list[float] = []
    for collection in pca.collections:
        offsets = np.asarray(collection.get_offsets(), dtype=float)
        if offsets.ndim != 2 or len(offsets) != 1:
            continue
        size = float(np.atleast_1d(collection.get_sizes())[0])
        point = (round(float(offsets[0, 0]), 4), round(float(offsets[0, 1]), 4))
        if size <= 20:
            small.append(point)
        elif size >= 30:
            large.append(point)
            centroid_sizes.append(size)
    embedding = data.embedding.reset_index(drop=True)
    order = point_draw_order(len(embedding))
    assert int(POINT_DRAW_SEED) == 42
    expected = [
        (
            round(float(embedding.loc[index, "PC1"]), 4),
            round(float(embedding.loc[index, "PC2"]), 4),
        )
        for index in order
    ]
    assert small == expected
    assert not np.array_equal(order, np.arange(len(order)))
    centroids = {
        (
            round(float(block["PC1"].mean()), 4),
            round(float(block["PC2"].mean()), 4),
        )
        for _, block in embedding.groupby("regime")
    }
    assert len(large) == 12
    assert set(large) == centroids
    assert centroid_sizes == [40.0] * 12
    assert pca.child_axes == []
    _assert_loading_compass(pca, data)


def _assert_loading_compass(pca: plt.Axes, data) -> None:
    """The four loadings share a lower-left origin and keep their PC directions."""
    arrows = [
        text
        for text in pca.texts
        if isinstance(text, Annotation) and text.arrow_patch is not None
    ]
    assert len(arrows) == 4
    starts = [np.asarray(text.xyann, dtype=float) for text in arrows]
    origin = starts[0]
    assert all(np.allclose(start, origin) for start in starts)
    assert not np.allclose(origin, 0.0)
    assert -9.5 < float(origin[0]) < -4.5
    assert -10.5 < float(origin[1]) < -5.5
    loadings = []
    for name in select_dominant_loadings(data.loadings):
        vector = np.array(
            [
                float(data.loadings.at[name, "PC1"]),
                float(data.loadings.at[name, "PC2"]),
            ],
            dtype=float,
        )
        loadings.append(vector / np.linalg.norm(vector))
    for text in arrows:
        delta = np.asarray(text.xy, dtype=float) - origin
        direction = delta / np.linalg.norm(delta)
        assert max(float(np.dot(direction, unit)) for unit in loadings) > 0.999
    assert len([patch for patch in pca.patches if isinstance(patch, Circle)]) == 1


def _assert_callouts_inside_snr20(fig: plt.Figure) -> None:
    """Reference and Primary cell must sit inside the SNR = 20 dB axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    host = next(
        text.axes
        for text in fig.findobj(plt.Text)
        if text.get_text() == r"$\mathrm{SNR}=20\,\mathrm{dB}$"
    )
    assert host is not None
    panel = host.get_window_extent(renderer)
    for label in ("Reference", "Primary cell"):
        artist = next(text for text in fig.findobj(plt.Text) if text.get_text() == label and text.axes is host)
        box = artist.get_window_extent(renderer)
        assert box.x0 >= panel.x0 - 1.0, label
        assert box.x1 <= panel.x1 + 1.0, label
        assert box.y0 >= panel.y0 - 1.0, label
        assert box.y1 <= panel.y1 + 1.0, label


def test_figure_s8_family_matrices_are_annotated() -> None:
    fig = ManuscriptFigureS8(load_figure2_data()).build()
    try:
        blob = _blob(fig)
        letters = _letter_positions(fig)
        assert set(letters) == {"(a)", "(b)", "(c)", "(d)"}
        assert abs(letters["(a)"][0] - letters["(c)"][0]) < 1e-9
        assert abs(letters["(b)"][0] - letters["(d)"][0]) < 1e-9
        assert abs(letters["(a)"][1] - letters["(b)"][1]) < 1e-9
        for family in FAMILY_PUBLICATION_ORDER:
            assert f"{family_label(family)} · RF" in blob
        assert "Full · RF" not in blob
        assert "1. White noise" in blob
        assert "12. Regime switching" in blob
        assert "Recall (%)" in blob
        assert "Global Silhouette" not in blob
        for token in _FORBIDDEN:
            assert token not in blob
        assert fig.get_suptitle() in {"", None}
        heatmaps = [axis for axis in fig.axes if axis.images]
        assert len(heatmaps) == 4
        for axis in heatmaps:
            percent = axis.images[0].get_array()
            assert np.allclose(np.asarray(percent, dtype=float).sum(axis=1), 100.0)
            assert axis.get_aspect() == 1.0 or axis.get_aspect() == "equal"
        digits = {
            text.get_text()
            for text in fig.findobj(plt.Text)
            if text.get_text().isdigit()
        }
        assert {str(index) for index in range(1, 13)} <= digits
        assert "5" in digits
    finally:
        plt.close(fig)


def test_figure2_text_does_not_overlap() -> None:
    fig = ManuscriptFigure2(load_figure2_data()).build()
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
            if extent.width <= 0.0 or extent.height <= 0.0:
                continue
            boxes.append((content, extent))
            assert extent.x0 > -2.0, content
            assert extent.y0 > -2.0, content
            assert extent.x1 < width_px + 2.0, content
            assert extent.y1 < height_px + 2.0, content
        overlaps: list[tuple[str, str]] = []
        for index, (left, left_box) in enumerate(boxes):
            for right, right_box in boxes[index + 1 :]:
                intersection = Bbox.intersection(left_box, right_box)
                if intersection is None:
                    continue
                if intersection.width > 3.0 and intersection.height > 2.5:
                    overlaps.append((left, right))
        assert overlaps == [], overlaps[:12]
    finally:
        plt.close(fig)


def test_figure2_pdf_keeps_vector_text_and_a_heatmap(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_2.pdf"
    ManuscriptFigure2(load_figure2_data()).save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert 0.75 <= width / height <= 1.15
