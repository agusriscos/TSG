"""Figure 7: cached RQ4 numbers, canonical labels, and a vector-text PDF."""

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
    Figure7Style,
    InvarianceMatrixFigure,
    annotation_color,
    format_three,
    load_figure7_data,
    method_color,
    row_label,
    row_order,
    text_color_on_rgba,
)
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import FAMILY_PUBLICATION_LABELS

# Section 4.4 anchors. Drift is the median normalized descriptor error and
# the second entry is the Random Forest out-of-distribution Delta Macro-F1.
_ANCHORS = {
    ("NVG", "affine"): ("0.000", "0.000"),
    ("HVG", "affine"): ("0.000", "0.000"),
    ("RN", "affine"): ("0.000", "0.000"),
    ("kNN", "affine"): ("0.000", "0.000"),
    ("STN", "affine"): ("0.000", "0.000"),
    ("OPN", "affine"): ("0.000", "0.000"),
    ("Correlation", "affine"): ("0.000", "0.000"),
    ("Segment", "affine"): ("0.000", "0.000"),
    ("full", "affine"): ("0.000", "0.000"),
    ("HVG", "monotone"): ("0.000", "0.000"),
    ("OPN", "monotone"): ("0.000", "0.000"),
    ("STN", "monotone"): ("0.000", "0.000"),
    ("kNN", "monotone"): ("0.017", "−0.025"),
    ("kNN", "outliers"): ("0.106", "−0.046"),
    ("RN", "downsample"): ("0.066", "−0.462"),
    ("Correlation", "monotone"): ("0.033", "−0.212"),
    ("Segment", "quantize"): ("0.125", "−0.131"),
    ("Segment", "downsample"): ("0.052", "−0.031"),
    ("Segment", "snr_10"): ("0.153", "−0.147"),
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
    "NVG",
    "HVG",
    "RN",
    "kNN",
    "STN",
    "OPN",
    "Correlation",
    "Segment",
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


def _heatmap(fig: plt.Figure) -> plt.Axes:
    matches = [
        axis
        for axis in fig.axes
        if axis.images and np.shape(axis.images[0].get_array()) == (9, 6)
    ]
    assert len(matches) == 1
    return matches[0]


def test_cached_anchors_match_section_4_4() -> None:
    data = load_figure7_data()
    assert row_order() == _ROW_LABELS[:8] + ("full",)
    assert data.full_feature_count == "105"
    assert len(data.cells) == 9 * 6
    for (method, transform), expected in _ANCHORS.items():
        cell = data.cell(method, transform)
        assert (format_three(cell.drift), format_three(cell.delta_f1)) == expected
    segment = [
        format_three(data.cell("Segment", transform).delta_f1)
        for transform in ("quantize", "downsample", "snr_10")
    ]
    assert segment == ["−0.131", "−0.031", "−0.147"]
    for method in row_order():
        cell = data.cell(method, "affine")
        assert cell.annotation() == "0.000\n0.000"


def test_color_encodes_delta_f1_and_contrast_tracks_the_cell() -> None:
    data = load_figure7_data()
    fig = InvarianceMatrixFigure(data).build()
    try:
        heat = _heatmap(fig)
        image = heat.images[0]
        assert image.get_clim() == (DELTA_VMIN, DELTA_VMAX)
        shown = np.asarray(image.get_array(), dtype=float)
        expected = np.array(
            [
                [data.cell(method, transform).delta_value for transform in TRANSFORM_ORDER]
                for method in row_order()
            ],
            dtype=float,
        )
        assert shown.shape == (9, 6)
        assert np.allclose(shown, expected, atol=1e-8)
        # RN downsampling is a small drift with a large loss. Color follows the loss.
        rn_down = data.cell("RN", "downsample")
        assert rn_down.drift_value < 0.1
        assert shown[row_order().index("RN"), TRANSFORM_ORDER.index("downsample")] == pytest.approx(
            rn_down.delta_value
        )
        texts = {
            (int(round(text.get_position()[0])), int(round(text.get_position()[1]))): text
            for text in heat.texts
            if _is_cell_annotation(text.get_text())
        }
        assert len(texts) == 54
        for row, method in enumerate(row_order()):
            for column, transform in enumerate(TRANSFORM_ORDER):
                cell = data.cell(method, transform)
                artist = texts[(column, row)]
                assert artist.get_text() == cell.annotation()
                assert to_rgb(artist.get_color()) == pytest.approx(
                    to_rgb(annotation_color(cell.delta_value)),
                    abs=1e-6,
                )
        pale = text_color_on_rgba((1.0, 0.97, 0.74, 1.0))
        dark = text_color_on_rgba((0.50, 0.0, 0.15, 1.0))
        assert pale == "#222222"
        assert dark == "white"
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            assert axis.get_title() == ""
    finally:
        plt.close(fig)


def test_figure7_uses_canonical_labels_and_family_colors() -> None:
    fig = InvarianceMatrixFigure().build()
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
            "−0.025",
            "−0.046",
            "−0.462",
            "−0.212",
            "−0.147",
            "−0.031",
            "−0.9",
            "0.0",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert "Macro-F1" in blob
        names = next(axis for axis in fig.axes if not axis.images and axis.texts)
        label_colors = {
            text.get_text(): to_rgb(text.get_color())
            for text in names.texts
            if text.get_text() in _ROW_LABELS or text.get_text() in FAMILY_PUBLICATION_LABELS.values()
        }
        for method in row_order():
            label = row_label(method, "105")
            assert np.allclose(label_colors[label], to_rgb(method_color(method)), atol=0.02)
        for family, label in FAMILY_PUBLICATION_LABELS.items():
            assert np.allclose(label_colors[label], to_rgb(FAMILY_COLORS[family]), atol=0.02)
        ordered = [text.get_text() for text in names.texts if text.get_text() in _ROW_LABELS]
        assert ordered == list(_ROW_LABELS)
        columns = [
            text.get_text()
            for text in _heatmap(fig).texts
            if text.get_text() in TRANSFORM_LABELS.values()
        ]
        assert columns == [TRANSFORM_LABELS[name] for name in TRANSFORM_ORDER]
    finally:
        plt.close(fig)


def test_figure7_labels_do_not_overlap_and_colorbar_stays_inside() -> None:
    fig = InvarianceMatrixFigure().build()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        figure_box = fig.bbox
        boxes: list[tuple[str, object]] = []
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
        for index, (left_label, left_box) in enumerate(boxes):
            for right_label, right_box in boxes[index + 1 :]:
                assert not left_box.overlaps(right_box), f"{left_label!r} overlaps {right_label!r}"
        colorbar = next(axis for axis in fig.axes if "Macro" in axis.get_ylabel())
        label_box = colorbar.yaxis.label.get_window_extent(renderer)
        assert label_box.x1 < figure_box.x1 - 4.0
        assert label_box.width > 8.0
    finally:
        plt.close(fig)


def test_figure7_pdf_keeps_vector_text_and_a_raster_heatmap(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_7.pdf"
    InvarianceMatrixFigure().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" in raw
    assert b"/Font" in raw
    assert Figure7Style().pad_inches == 0.06
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 400.0
    assert height > 250.0
