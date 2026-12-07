"""Figure 1 schematic: labels, palette, aspect, and a vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from tsg.audit.manuscript_figure1 import PipelineFigureStyle, PipelineSchematic
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    FAMILY_BASE_METHODS,
    FAMILY_PUBLICATION_ORDER,
    family_label,
    method_label,
)

_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "fbm_antipersistent",
    "fbm_persistent",
    "logistic_weak",
    "regime_switching",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_figure1_uses_canonical_labels_and_s7_palette() -> None:
    fig = PipelineSchematic().build()
    try:
        blob = _blob(fig)
        for family in FAMILY_PUBLICATION_ORDER:
            assert family_label(family) in blob
            for method in FAMILY_BASE_METHODS[family]:
                assert method_label(method) in blob
        assert method_label("dHVG") in blob
        assert "RQ3 only" in blob
        assert "excluded from D" in blob
        assert r"D_{\mathrm{KL}}" in blob
        for token in (
            "RQ1",
            "RQ2",
            "RQ3",
            "RQ4",
            "RQ5",
            "105 active",
            "128 → 105 active",
            "raw levels",
            "Table S1",
            "connected, unweighted",
            "directed, weighted",
            "decoupled failure modes",
            "thresholded",
            r"\mathbf{x}",
            r"\mathbf{D}",
        ):
            assert token in blob
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            assert axis.get_title() == ""
        faces = {
            patch.get_facecolor()
            for patch in fig.findobj(FancyBboxPatch)
        }
        assert faces  # palette bands and audit boxes are drawn
        for family in FAMILY_PUBLICATION_ORDER:
            assert FAMILY_COLORS[family].startswith("#")
    finally:
        plt.close(fig)


def test_figure1_text_does_not_overlap() -> None:
    from matplotlib.transforms import Bbox

    fig = PipelineSchematic().build()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes: list[tuple[str, Bbox]] = []
        for text in fig.findobj(plt.Text):
            content = text.get_text().strip()
            if not content:
                continue
            extent = text.get_window_extent(renderer)
            pad = 1.0
            boxes.append(
                (
                    content,
                    Bbox.from_extents(
                        extent.x0 + pad,
                        extent.y0 + pad,
                        extent.x1 - pad,
                        extent.y1 - pad,
                    ),
                )
            )
        overlaps: list[tuple[str, str]] = []
        for index, (left, left_box) in enumerate(boxes):
            for right, right_box in boxes[index + 1 :]:
                intersection = Bbox.intersection(left_box, right_box)
                if intersection is None:
                    continue
                if intersection.width > 2.0 and intersection.height > 2.0:
                    overlaps.append((left, right))
        assert overlaps == []
        hvg_box = next(box for label, box in boxes if label == "HVG")
        dhvg_box = next(box for label, box in boxes if label == "dHVG")
        # Display y grows upward: the dashed chip must sit fully below HVG.
        gap_px = hvg_box.y0 - dhvg_box.y1
        assert gap_px > 8.0, gap_px
        width_px, height_px = fig.get_size_inches() * fig.dpi
        for content, extent in boxes:
            assert extent.x0 > 0.0, content
            assert extent.x1 < width_px, content
            assert extent.y0 > 0.0, content
            assert extent.y1 < height_px, content
    finally:
        plt.close(fig)


def test_figure1_pdf_is_vector_and_panoramic(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_1.pdf"
    PipelineSchematic(PipelineFigureStyle()).save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    ratio = width / height
    assert 2.45 <= ratio <= 2.70
