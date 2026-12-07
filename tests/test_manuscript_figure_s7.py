"""Figure S7: trajectory-level mean z-scores, rules, and an uncropped PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from tsg.audit.manuscript_figure_s7 import (
    _COLUMN_COUNTS,
    _population_zscores,
    ManuscriptFigureS7,
    FigureS7Style,
    colorbar_extend,
    format_z,
    load_figure_s7_data,
)
from tsg.audit.publication_labels import REGIME_PUBLICATION_ORDER, regime_label

_TEXT_WIDTH_IN = 164.6 / 25.4
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "fbm_antipersistent",
    "logistic_weak",
    "nvg_c",
    "visibility__",
)
_METHOD_LABELS = ("NVG", "HVG", "RN", "kNN", "STN", "OPN", "Correlation", "Segment")
_FAMILY_LABELS = ("Visibility", "Proximity", "Transition", "Similarity")


def test_figure_s7_profile_is_the_mean_of_trajectory_zscores() -> None:
    data = load_figure_s7_data()
    assert data.profile.shape == (12, 105)
    assert data.n_trajectories == 240
    assert data.realizations == 20
    assert list(data.profile.index) == list(REGIME_PUBLICATION_ORDER)
    counts = [(family, method, end - start) for family, method, start, end in data.blocks]
    assert counts == list(_COLUMN_COUNTS)
    assert sum(count for _, _, count in counts) == 105
    assert colorbar_extend(data.z_min, data.z_max) == "both"
    assert format_z(data.z_min) == "-3.316"
    assert format_z(data.z_max) == "3.279"
    assert data.z_min < -2.0
    assert data.z_max > 2.0

    from tsg.audit.artifacts import load_features_npz
    from tsg.audit.manuscript_figure_s7 import default_features_path
    from tsg.audit.publication_labels import ordered_feature_names

    loaded = load_features_npz(default_features_path())
    names = [str(name) for name in loaded["feature_names"]]
    ordered = ordered_feature_names(names)
    values = np.asarray(loaded["X"], dtype=float)[:, [names.index(name) for name in ordered]]
    scaled = StandardScaler().fit_transform(values)
    np.testing.assert_allclose(_population_zscores(values), scaled, atol=1e-10)
    regimes = np.asarray(loaded["y"])
    for row, regime in enumerate(REGIME_PUBLICATION_ORDER):
        expected = scaled[regimes == regime].mean(axis=0)
        np.testing.assert_allclose(data.profile.iloc[row].to_numpy(), expected, atol=1e-10)


def test_figure_s7_labels_rules_and_truncated_scale() -> None:
    figure = ManuscriptFigureS7().build()
    try:
        assert figure._suptitle is None
        heat = next(axis for axis in figure.axes if len(axis.images) == 1)
        assert heat.get_title() == ""
        assert [tick.get_text() for tick in heat.get_xticklabels()] == []
        assert [tick.get_text() for tick in heat.get_yticklabels()] == [
            regime_label(name) for name in REGIME_PUBLICATION_ORDER
        ]
        image = heat.images[0]
        assert image.get_cmap().name == "RdBu_r"
        assert image.get_clim() == (-2.0, 2.0)
        assert image.colorbar is not None
        assert image.colorbar.extend == "both"
        assert image.colorbar.ax.get_ylabel() == "Mean z-score"

        texts = [text.get_text() for text in figure.findobj(plt.Text) if text.get_text().strip()]
        for label in _FAMILY_LABELS:
            assert label in texts
        for label in _METHOD_LABELS:
            assert texts.count(label) == 1
        for forbidden in _FORBIDDEN:
            assert all(forbidden not in text for text in texts)

        rules = list(heat.lines)
        assert len(rules) == 7
        family = [line for line in rules if line.get_linewidth() >= 1.6]
        method = [line for line in rules if line.get_linewidth() < 1.6]
        assert len(family) == 3
        assert len(method) == 4
        for line in family:
            assert line.get_linestyle() in {"solid", "-"}
            assert line.get_linewidth() == 1.9
        for line in method:
            assert line.get_linestyle() not in {"solid", "-"}
            assert line.get_linewidth() == 0.9
        for line in rules:
            assert abs(float(line.get_xdata()[0]) - float(line.get_xdata()[1])) < 1e-6
            assert abs(float(line.get_ydata()[0]) - float(line.get_ydata()[1])) > 1e-6
    finally:
        plt.close(figure)


def test_figure_s7_text_fits_and_colorbar_label_has_room() -> None:
    figure = ManuscriptFigureS7().build()
    try:
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        figure_box = figure.bbox
        margin = figure.dpi * 0.06
        boxes: list[tuple[str, object, float]] = []
        for text in figure.findobj(plt.Text):
            label = text.get_text().replace("\n", " ").strip()
            if not label or not text.get_visible():
                continue
            extent = text.get_window_extent(renderer)
            if extent.width < 2.0 or extent.height < 2.0:
                continue
            assert extent.x0 > figure_box.x0 + 1.0, label
            assert extent.x1 < figure_box.x1 - margin, label
            assert extent.y0 > figure_box.y0 + 1.0, label
            assert extent.y1 < figure_box.y1 - 1.0, label
            boxes.append((label, extent, float(text.get_fontsize())))
        assert min(size for _, _, size in boxes) >= 8.0 - 1e-6
        for index, (left_label, left_box, _) in enumerate(boxes):
            for right_label, right_box, _ in boxes[index + 1 :]:
                overlap_x = min(left_box.x1, right_box.x1) - max(left_box.x0, right_box.x0)
                overlap_y = min(left_box.y1, right_box.y1) - max(left_box.y0, right_box.y0)
                assert overlap_x <= 1.0 or overlap_y <= 1.0, (
                    left_label,
                    right_label,
                    overlap_x,
                    overlap_y,
                )
        colorbar = next(axis for axis in figure.axes if axis.get_ylabel() == "Mean z-score")
        label_box = colorbar.yaxis.label.get_window_extent(renderer)
        assert label_box.x1 < figure_box.x1 - margin
        assert label_box.width > 8.0
    finally:
        plt.close(figure)


def test_figure_s7_pdf_embeds_dejavu_without_type3(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_S7.pdf"
    ManuscriptFigureS7().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" in raw
    assert b"DejaVuSans" in raw
    assert b"/Subtype /Type3" not in raw
    assert b"Type3" not in raw
    assert FigureS7Style().pad_inches >= 0.14
    assert plt.rcParams["pdf.fonttype"] == 42
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width_pt = float(match.group(1))
    height_pt = float(match.group(2))
    scale = _TEXT_WIDTH_IN / (width_pt / 72.0)
    assert scale * 8.0 >= 7.0
    assert 430.0 < width_pt < 520.0
    assert height_pt < width_pt
