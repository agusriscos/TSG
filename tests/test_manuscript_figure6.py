"""Figure 6: cached RQ3 numbers, canonical labels, and a vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from tsg.audit.manuscript_figure6 import (
    TABLE6_REGIMES,
    TABLE6_VIEWS,
    SurrogateDecompositionFigure,
    format_panel_a,
    format_panel_b_auroc,
    format_panel_b_median,
    format_panel_b_p,
    load_figure6_data,
    regime_tick,
    view_color,
    view_name,
)
from tsg.audit.publication_labels import regime_label

# Table 6, Panel A. Printed with the two-step half-up rule. Order:
# F1_orig, F1_shuf, Delta_T, Delta_lin, Delta_(IAAFT-FT), Delta_NL.
_TABLE_A = {
    ("visibility", "random_forest"): ("0.963", "0.642", "0.321", "+0.168", "+0.107", "+0.046"),
    ("visibility", "logistic"): ("0.963", "0.512", "0.452", "+0.211", "+0.216", "+0.024"),
    ("transition", "random_forest"): ("0.889", "0.120", "0.769", "+0.533", "+0.023", "+0.213"),
    ("transition", "logistic"): ("0.788", "0.048", "0.740", "+0.519", "+0.123", "+0.099"),
    ("proximity", "random_forest"): ("0.971", "0.876", "0.095", "-0.267", "+0.297", "+0.065"),
    ("proximity", "logistic"): ("0.970", "0.834", "0.136", "-0.247", "+0.327", "+0.056"),
    ("similarity", "random_forest"): ("0.942", "0.275", "0.667", "+0.433", "+0.240", "-0.006"),
    ("similarity", "logistic"): ("0.913", "0.364", "0.549", "+0.340", "+0.253", "-0.044"),
    ("full", "random_forest"): ("0.978", "0.863", "0.115", "-0.089", "+0.197", "+0.007"),
    ("full", "logistic"): ("0.986", "0.768", "0.217", "-0.124", "+0.312", "+0.030"),
}
_PANEL_A_KEYS = (
    ("f1_orig", False),
    ("f1_shuf", False),
    ("delta_t", False),
    ("delta_lin", True),
    ("delta_iaaft_ft", True),
    ("delta_nl", True),
)
# Table 6, Panel B, Random Forest AUROC in column order.
_TABLE_B = {
    "white_noise": ("0.306", "0.456", "0.506", "0.388", "0.300"),
    "arma_correlated": ("0.650", "0.450", "0.288", "0.294", "0.362"),
    "quasiperiodic": ("0.925", "0.762", "0.888", "0.638", "0.938"),
    "lorenz": ("0.950", "0.688", "0.950", "0.988", "1.000"),
    "rossler": ("0.938", "0.988", "0.912", "0.775", "0.975"),
    "henon": ("1.000", "1.000", "1.000", "1.000", "1.000"),
    "logistic": ("1.000", "1.000", "1.000", "1.000", "1.000"),
}
# Medians Orig / IAAFT and the printed p-value.
_TABLE_KL = {
    "white_noise": ("0.0096", "0.0108", "0.674"),
    "arma_correlated": ("0.0094", "0.0065", "0.674"),
    "quasiperiodic": ("0.0090", "0.0107", "0.571"),
    "lorenz": ("0.0080", "0.0089", "0.756"),
    "rossler": ("0.0076", "0.0205", "0.261"),
    "henon": ("0.1744", "0.0234", r"<10^{-4}"),
    "logistic": ("0.2857", "0.0218", r"<10^{-4}"),
}
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "random_forest",
    "fbm_antipersistent",
    "rossler",
    "henon",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_cached_numbers_match_table6() -> None:
    data = load_figure6_data()
    for (family, model), expected in _TABLE_A.items():
        row = data.decomposition_cell(family, model)
        printed = tuple(
            format_panel_a(row.token(key), signed=signed) for key, signed in _PANEL_A_KEYS
        )
        assert printed == expected
        total = row.value("f1_shuf") + row.value("delta_lin")
        total += row.value("delta_iaaft_ft") + row.value("delta_nl")
        assert total == pytest.approx(row.value("f1_orig"), abs=1e-8)

    for regime, expected in _TABLE_B.items():
        printed = tuple(
            format_panel_b_auroc(data.auroc_cell(regime, view).auroc) for view in TABLE6_VIEWS
        )
        assert printed == expected

    for regime, expected in _TABLE_KL.items():
        cell = data.irreversibility_cell(regime)
        assert format_panel_b_median(cell.median_original) == expected[0]
        assert format_panel_b_median(cell.median_iaaft) == expected[1]
        assert format_panel_b_p(cell.p_value) == expected[2]
        original = data.kl_values(regime, "original")
        iaaft = data.kl_values(regime, "iaaft")
        assert abs(float(np.median(original)) - float(cell.median_original)) < 1e-8
        assert abs(float(np.median(iaaft)) - float(cell.median_iaaft)) < 1e-8
        assert cell.significant is (regime in {"henon", "logistic"})


def test_figure6_uses_canonical_labels_and_family_colors() -> None:
    fig = SurrogateDecompositionFigure().build()
    try:
        blob = _blob(fig)
        for token in (
            "(a)",
            "(b)",
            "(c)",
            "Visibility",
            "Transition",
            "Proximity",
            "Similarity",
            "Full",
            "RF Macro-F1",
            "RF AUROC",
            r"$\mathrm{F1}_{\mathrm{shuf}}$",
            r"$\Delta_{\mathrm{lin}}$",
            r"$\Delta_{(\mathrm{IAAFT}-\mathrm{FT})}$",
            r"$\Delta_{\mathrm{NL}}$",
            r"$\mathrm{F1}_{\mathrm{orig}}$",
            r"null $\mathrm{AUROC}=0.50$",
            r"$D_{\mathrm{KL}}^{(\mathrm{dHVG})}$",
            r"$p<10^{-4}$",
            "$-0.267$",
            "$-0.089$",
            "$-0.006$",
            "0.971",
            "Original",
            "Shuffled",
            "FT",
            "IAAFT",
            "Hénon",
            "Rössler",
            "Quasiperiodic",
        ):
            assert token in blob, token
        assert blob.count(r"$p<10^{-4}$") == 2
        for regime in TABLE6_REGIMES:
            assert regime_label(regime).split()[0] in blob
            assert regime_tick(regime) in blob
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert fig.get_suptitle() in {"", None}
        for axis in fig.axes:
            assert axis.get_title() == ""

        decomposition, auroc, kl = fig.axes[:3]
        assert kl.get_yscale() == "log"
        tick_colors = [to_rgb(tick.get_color()) for tick in decomposition.get_xticklabels()]
        for view, color in zip(TABLE6_VIEWS, tick_colors, strict=True):
            assert np.allclose(color, to_rgb(view_color(view)), atol=0.02)
            assert view_name(view) in {tick.get_text() for tick in decomposition.get_xticklabels()}

        negatives = [
            patch.get_height()
            for patch in decomposition.patches
            if isinstance(patch, Rectangle) and patch.get_height() < 0.0
        ]
        assert len(negatives) == 3
        assert min(negatives) == pytest.approx(-0.2673778602, abs=1e-8)

        bars = [patch for patch in auroc.patches if isinstance(patch, Rectangle)]
        assert len(bars) == 35
        for index, bar in enumerate(bars):
            expected = to_rgb(view_color(TABLE6_VIEWS[index % len(TABLE6_VIEWS)]))
            assert np.allclose(bar.get_facecolor()[:3], expected, atol=0.02)
        nulls = [
            line
            for line in auroc.lines
            if len(line.get_ydata()) == 2 and np.allclose(line.get_ydata(), [0.5, 0.5])
        ]
        assert len(nulls) == 1

        points = [c for c in kl.collections if isinstance(c, PathCollection)]
        assert sum(len(c.get_offsets()) for c in points) == 7 * 4 * 20
        diamonds = [c for c in decomposition.collections if isinstance(c, PathCollection)]
        diamond_y = np.sort(np.concatenate([c.get_offsets()[:, 1] for c in diamonds]))
        expected_y = np.sort(
            [
                load_figure6_data().decomposition_cell(view, "random_forest").value("f1_orig")
                for view in TABLE6_VIEWS
            ]
        )
        assert np.allclose(diamond_y, expected_y, atol=1e-8)
    finally:
        plt.close(fig)


def test_figure6_labels_do_not_overlap() -> None:
    fig = SurrogateDecompositionFigure().build()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            boxes = []
            texts = list(ax.texts)
            if ax.get_legend() is not None:
                texts.extend(ax.get_legend().get_texts())
            for text in texts:
                label = text.get_text().strip()
                if not label:
                    continue
                boxes.append((label.replace("\n", " "), text.get_window_extent(renderer)))
            for index, (left_label, left_box) in enumerate(boxes):
                for right_label, right_box in boxes[index + 1 :]:
                    assert not left_box.overlaps(right_box), (
                        f"{left_label!r} overlaps {right_label!r}"
                    )
    finally:
        plt.close(fig)


def test_figure6_pdf_is_vector(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_6.pdf"
    SurrogateDecompositionFigure().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 200.0
    assert height > 200.0
