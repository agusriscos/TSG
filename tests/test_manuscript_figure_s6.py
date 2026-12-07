"""Figure S6: family-level RQ4 numbers, canonical labels, and a vector-text PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from tsg.audit.manuscript_figure7 import (
    DELTA_VMAX,
    DELTA_VMIN,
    TRANSFORM_LABELS,
    TRANSFORM_ORDER,
    annotation_color,
    format_three,
)
from tsg.audit.manuscript_figure_s6 import (
    FamilyInvarianceFigure,
    FigureS6Style,
    load_figure_s6_data,
    row_color,
    row_label,
    row_order,
)
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import FAMILY_PUBLICATION_LABELS

# Table S3 Panel B / C anchors (family aggregates + Full).
_RF_ANCHORS = {
    ("visibility", "affine"): ("0.000", "0.000"),
    ("visibility", "monotone"): ("0.020", "−0.205"),
    ("visibility", "outliers"): ("0.579", "−0.701"),
    ("visibility", "quantize"): ("1.284", "−0.936"),
    ("visibility", "downsample"): ("0.211", "−0.463"),
    ("visibility", "snr_10"): ("0.525", "−0.794"),
    ("proximity", "quantize"): ("2.790", "−0.929"),
    ("proximity", "outliers"): ("0.171", "−0.125"),
    ("transition", "monotone"): ("0.000", "0.000"),
    ("transition", "downsample"): ("0.125", "−0.630"),
    ("similarity", "quantize"): ("0.132", "−0.538"),
    ("similarity", "downsample"): ("0.047", "−0.376"),
    ("full", "monotone"): ("0.012", "−0.098"),
    ("full", "quantize"): ("0.682", "−0.684"),
    ("full", "snr_10"): ("0.524", "−0.836"),
}
_LR_ANCHORS = {
    ("visibility", "outliers"): "−0.920",
    ("visibility", "quantize"): "−0.881",
    ("proximity", "monotone"): "−0.587",
    ("proximity", "quantize"): "−0.938",
    ("transition", "monotone"): "0.000",
    ("transition", "downsample"): "−0.733",
    ("similarity", "quantize"): "−0.309",
    ("similarity", "snr_10"): "−0.435",
    ("full", "quantize"): "−0.951",
    ("full", "snr_10"): "−0.885",
}
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "random_forest",
    "snr_10",
    "quantize",
    "fbm_antipersistent",
)
_ROW_LABELS = (
    "Visibility",
    "Proximity",
    "Transition",
    "Similarity",
    "Full (105)",
)


def _is_cell_annotation(label: str) -> bool:
    lines = label.split("\n")
    if len(lines) != 2:
        return False
    for line in lines:
        body = line.replace("−", "").replace(".", "", 1)
        if not body.isdigit():
            return False
    return True


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def _heatmaps(fig: plt.Figure) -> list[plt.Axes]:
    matches = [
        axis
        for axis in fig.axes
        if axis.images and np.shape(axis.images[0].get_array()) == (5, 6)
    ]
    assert len(matches) == 2
    # Panel (a) is above panel (b) in figure coordinates.
    return sorted(matches, key=lambda axis: axis.get_position().y0, reverse=True)


def test_cached_anchors_match_table_s3() -> None:
    data = load_figure_s6_data()
    assert row_order() == ("visibility", "proximity", "transition", "similarity", "full")
    assert data.full_feature_count == "105"
    assert len(data.cells) == 5 * 6
    for (family, transform), expected in _RF_ANCHORS.items():
        cell = data.cell(family, transform)
        assert (format_three(cell.drift), format_three(cell.delta_rf)) == expected
    for (family, transform), expected in _LR_ANCHORS.items():
        cell = data.cell(family, transform)
        assert format_three(cell.delta_lr) == expected
    # Deepest RF loss must remain printable and at/below the color floor.
    vis_q = data.cell("visibility", "quantize")
    assert format_three(vis_q.delta_rf) == "−0.936"
    assert vis_q.delta_rf_value < DELTA_VMIN
    for family in row_order():
        cell = data.cell(family, "affine")
        assert cell.annotation_rf() == "0.000\n0.000"
        assert cell.annotation_lr() == "0.000\n0.000"


def test_color_encodes_delta_and_panels_share_scale() -> None:
    data = load_figure_s6_data()
    fig = FamilyInvarianceFigure(data).build()
    try:
        heat_a, heat_b = _heatmaps(fig)
        for heat, attr in ((heat_a, "delta_rf_value"), (heat_b, "delta_lr_value")):
            image = heat.images[0]
            assert image.get_clim() == (DELTA_VMIN, DELTA_VMAX)
            shown = np.asarray(image.get_array(), dtype=float)
            expected = np.array(
                [
                    [
                        getattr(data.cell(family, transform), attr)
                        for transform in TRANSFORM_ORDER
                    ]
                    for family in row_order()
                ],
                dtype=float,
            )
            assert shown.shape == (5, 6)
            assert np.allclose(shown, expected, atol=1e-8)
            texts = {
                (int(round(text.get_position()[0])), int(round(text.get_position()[1]))): text
                for text in heat.texts
                if _is_cell_annotation(text.get_text())
            }
            assert len(texts) == 30
            for row, family in enumerate(row_order()):
                for column, transform in enumerate(TRANSFORM_ORDER):
                    cell = data.cell(family, transform)
                    artist = texts[(column, row)]
                    if attr == "delta_rf_value":
                        assert artist.get_text() == cell.annotation_rf()
                        delta = cell.delta_rf_value
                    else:
                        assert artist.get_text() == cell.annotation_lr()
                        delta = cell.delta_lr_value
                    assert to_rgb(artist.get_color()) == pytest.approx(
                        to_rgb(annotation_color(delta)),
                        abs=1e-6,
                    )
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            assert axis.get_title() == ""
        blob = _blob(fig)
        assert "(a)" in blob
        assert "(b)" in blob
        assert "ΔMacro-F1 (RF)" in blob or "Macro-F1 (RF)" in blob
        assert "ΔMacro-F1 (LR)" in blob or "Macro-F1 (LR)" in blob
    finally:
        plt.close(fig)


def test_figure_s6_uses_canonical_labels_and_family_colors() -> None:
    fig = FamilyInvarianceFigure().build()
    try:
        blob = _blob(fig)
        for token in (
            "Visibility",
            "Proximity",
            "Transition",
            "Similarity",
            "Full (105)",
            "Affine",
            "scaling",
            "Monotone",
            "warp",
            "Impulsive",
            "outliers",
            "Quantization",
            "Decimation",
            "10 dB",
            "noise",
            "median normalized drift",
            "0.000",
            "−0.936",
            "−0.929",
            "−0.951",
            "−0.9",
            "0.0",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert "Macro-F1" in blob
        name_axes = [
            axis
            for axis in fig.axes
            if not axis.images and axis.texts and not axis.get_ylabel()
        ]
        assert len(name_axes) == 2
        for names in name_axes:
            label_colors = {
                text.get_text(): to_rgb(text.get_color())
                for text in names.texts
                if text.get_text() in _ROW_LABELS
            }
            for family in row_order():
                label = row_label(family, "105")
                assert np.allclose(label_colors[label], to_rgb(row_color(family)), atol=0.02)
            for family, label in FAMILY_PUBLICATION_LABELS.items():
                assert np.allclose(label_colors[label], to_rgb(FAMILY_COLORS[family]), atol=0.02)
            ordered = [text.get_text() for text in names.texts if text.get_text() in _ROW_LABELS]
            assert ordered == list(_ROW_LABELS)
        for heat in _heatmaps(fig):
            columns = [
                text.get_text()
                for text in heat.texts
                if text.get_text() in TRANSFORM_LABELS.values()
            ]
            assert columns == [TRANSFORM_LABELS[name] for name in TRANSFORM_ORDER]
    finally:
        plt.close(fig)


def test_figure_s6_labels_do_not_overlap_and_colorbar_stays_inside() -> None:
    figure_builder = FamilyInvarianceFigure()
    fig = figure_builder.build()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        figure_box = fig.bbox
        boxes: list[tuple[str, object]] = []
        title = None
        for text in fig.findobj(plt.Text):
            label = text.get_text().strip()
            if not label or not text.get_visible():
                continue
            extent = text.get_window_extent(renderer)
            if extent.width < 2.0 or extent.height < 2.0:
                continue
            assert extent.x0 > figure_box.x0 + 0.5, label
            assert extent.x1 < figure_box.x1 - 0.5, label
            assert extent.y0 > figure_box.y0 + 0.5, label
            assert extent.y1 < figure_box.y1 - 0.5, label
            boxes.append((label.replace("\n", " "), extent))
            if label in {"ΔMacro-F1", "\u0394Macro-F1"}:
                title = text
        for index, (left_label, left_box) in enumerate(boxes):
            for right_label, right_box in boxes[index + 1 :]:
                assert not left_box.overlaps(right_box), f"{left_label!r} overlaps {right_label!r}"
        assert title is not None
        title_box = title.get_window_extent(renderer)
        assert title_box.x1 < figure_box.x1 - 4.0
        assert title_box.width > 8.0
        colorbar = figure_builder._colorbar
        assert colorbar is not None
        assert colorbar.vmin == DELTA_VMIN
        assert colorbar.vmax == DELTA_VMAX
        assert colorbar.extend == "min"
    finally:
        plt.close(fig)


def test_figure_s6_pdf_keeps_vector_text_and_raster_heatmap(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_S6.pdf"
    FamilyInvarianceFigure().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" in raw
    assert b"/Font" in raw
    assert FigureS6Style().pad_inches >= 0.14
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 400.0
    assert height > 400.0


def test_figure_s6_pdf_keeps_colorbar_label_inside_mediabox(tmp_path: Path) -> None:
    """Complete ``ΔMacro-F1`` with >= 0.12 in white air to its right."""
    import fitz
    from PIL import Image

    destination = tmp_path / "Figure_S6.pdf"
    FamilyInvarianceFigure().save(destination)
    document = fitz.open(destination)
    page = document[0]
    spans = [
        span
        for block in page.get_text("dict")["blocks"]
        if block.get("type") == 0
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text") in {"ΔMacro-F1", "\u0394Macro-F1"}
    ]
    assert len(spans) == 1
    x0, y0, x1, y1 = spans[0]["bbox"]
    right_gap_in = (page.rect.width - x1) / 72.0
    assert right_gap_in >= 0.12, right_gap_in
    # Rotated 7.4 pt title: horizontal text-box width covers the glyph height.
    assert (x1 - x0) >= 7.0, x1 - x0
    assert (y1 - y0) >= 35.0, y1 - y0

    pixmap = page.get_pixmap(matrix=fitz.Matrix(4.0, 4.0), alpha=False)
    rgb = np.asarray(Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples))
    gray = rgb.mean(axis=2)
    ink = gray < 248
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    dpi = 288.0
    assert cols[0] / dpi >= 0.12
    assert (gray.shape[1] - 1 - cols[-1]) / dpi >= 0.12
    assert rows[0] / dpi >= 0.12
    assert (gray.shape[0] - 1 - rows[-1]) / dpi >= 0.12
    # Lower extend tip: a PathPatch triangle sits below the -0.9 tick.
    scale = 4.0
    tip = rgb[int(y1 * scale) : int(y1 * scale) + 80, int((x0 - 40) * scale) : int(x0 * scale)]
    assert tip.size > 0
    # Deep crimson from the extend tip must appear in that neighborhood.
    assert float(tip[:, :, 0].min()) < 120.0
    assert FigureS6Style().pad_inches >= 0.14
