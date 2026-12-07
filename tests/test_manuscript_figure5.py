"""Figure 5: cached RQ2 numbers, canonical labels, and a vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from tsg.audit.manuscript_figure5 import (
    CostAccuracyParetoFigure,
    load_figure5_data,
    pareto_callouts,
    round_half_up,
    round_table5_phi,
    sii_span_label,
)
from tsg.audit.pareto import pareto_front_mask
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import FAMILY_PUBLICATION_ORDER, family_label

# Panel A of Table 5. φ and CI use the two-step half-up rule.
_TABLE_PHI = {
    ("random_forest", "visibility"): (0.261, 0.230, 0.293),
    ("random_forest", "proximity"): (0.233, 0.200, 0.267),
    ("random_forest", "similarity"): (0.213, 0.180, 0.246),
    ("random_forest", "transition"): (0.209, 0.170, 0.245),
    ("logistic", "visibility"): (0.255, 0.223, 0.288),
    ("logistic", "proximity"): (0.229, 0.200, 0.257),
    ("logistic", "similarity"): (0.244, 0.217, 0.269),
    ("logistic", "transition"): (0.190, 0.160, 0.221),
}
_TABLE_SII = {
    ("random_forest", "vis+prox"): -0.307,
    ("random_forest", "vis+trans"): -0.294,
    ("random_forest", "vis+sim"): -0.287,
    ("random_forest", "prox+trans"): -0.263,
    ("random_forest", "prox+sim"): -0.283,
    ("random_forest", "trans+sim"): -0.259,
    ("logistic", "vis+prox"): -0.316,
    ("logistic", "vis+trans"): -0.237,
    ("logistic", "vis+sim"): -0.304,
    ("logistic", "prox+trans"): -0.202,
    ("logistic", "prox+sim"): -0.285,
    ("logistic", "trans+sim"): -0.253,
}
# Panel B rows that the manuscript prints. Times in ms, F1 to 3 decimals.
_TABLE_PARETO = {
    ("trans", "random_forest"): (12.0, 0.6, 0.823, 0.047, True),
    ("sim", "random_forest"): (37.5, 16.3, 0.840, 0.026, True),
    ("trans+sim", "random_forest"): (49.5, 15.9, 0.871, 0.051, True),
    ("vis", "random_forest"): (1572.9, 649.9, 0.915, 0.020, True),
    ("vis+trans", "random_forest"): (1584.9, 649.8, 0.921, 0.037, True),
    ("vis+sim", "random_forest"): (1610.4, 660.9, 0.926, 0.025, True),
    ("vis+prox", "random_forest"): (5189.4, 812.1, 0.943, 0.024, True),
    ("full", "random_forest"): (5238.9, 816.5, 0.929, 0.038, False),
    ("trans", "logistic"): (12.0, 0.6, 0.727, 0.034, True),
    ("sim", "logistic"): (37.5, 16.3, 0.869, 0.025, True),
    ("trans+sim", "logistic"): (49.5, 15.9, 0.863, 0.033, False),
    ("vis", "logistic"): (1572.9, 649.9, 0.891, 0.040, True),
    ("vis+trans", "logistic"): (1584.9, 649.8, 0.889, 0.038, False),
    ("vis+sim", "logistic"): (1610.4, 660.9, 0.924, 0.029, True),
    ("vis+prox", "logistic"): (5189.4, 812.1, 0.884, 0.019, False),
    ("full", "logistic"): (5238.9, 816.5, 0.931, 0.025, True),
}
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "random_forest",
    "vis+sim",
    "trans+sim",
    "fbm_antipersistent",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_cached_numbers_match_table5() -> None:
    data = load_figure5_data()
    assert len({row.key for row in data.subsets}) == 15
    assert len(data.subsets) == 30

    for row in data.phi:
        printed = (
            round_table5_phi(row.phi),
            round_table5_phi(row.ci_low),
            round_table5_phi(row.ci_high),
        )
        assert printed == _TABLE_PHI[(row.model, row.family)]
        assert row.n_bootstrap == 1000
        assert row.ci_low <= row.phi <= row.ci_high

    for row in data.sii:
        assert round_half_up(row.sii, 3) == _TABLE_SII[(row.model, row.pair)]
        assert row.sii < 0.0
    values = [row.sii for row in data.sii]
    assert round_half_up(min(values), 3) == -0.316
    assert round_half_up(max(values), 3) == -0.202
    rf = [row.sii for row in data.sii if row.model == "random_forest"]
    lr = [row.sii for row in data.sii if row.model == "logistic"]
    assert round_half_up(min(rf), 3) == -0.307
    assert round_half_up(max(rf), 3) == -0.259
    assert round_half_up(min(lr), 3) == -0.316
    assert round_half_up(max(lr), 3) == -0.202

    by_key = {(row.key, row.model): row for row in data.subsets}
    for key, expected in _TABLE_PARETO.items():
        row = by_key[key]
        printed = (
            round_half_up(row.time_ms_mean, 1),
            round_half_up(row.time_ms_std, 1),
            round_half_up(row.macro_f1_mean, 3),
            round_half_up(row.macro_f1_std, 3),
            row.on_pareto_front,
        )
        assert printed == expected

    for model in ("random_forest", "logistic"):
        rows = [row for row in data.subsets if row.model == model]
        mask = pareto_front_mask(
            np.array([row.time_ms_mean for row in rows]),
            np.array([row.macro_f1_mean for row in rows]),
        )
        assert list(mask) == [row.on_pareto_front for row in rows]

    baselines = {row.model: row for row in data.baselines}
    assert round_half_up(baselines["random_forest"].v_empty, 4) == 0.0128
    assert round_half_up(baselines["logistic"].v_empty, 4) == 0.0128
    assert round_half_up(baselines["random_forest"].v_full, 4) == 0.9294
    assert round_half_up(baselines["logistic"].v_full, 4) == 0.9306


def test_key_callouts_use_section_42_runtimes() -> None:
    data = load_figure5_data()
    callouts = {item.key: item for item in pareto_callouts(data.subsets)}
    assert callouts["trans"].text == "Transition\n12.0 ms"
    assert callouts["sim"].text == "Similarity\n37.5 ms"
    assert callouts["trans+sim"].text == "Transition + Similarity\n49.5 ms"
    assert callouts["vis+sim"].text == "Visibility + Similarity\n1.61 s"
    assert callouts["prox"].text == "Proximity\n(dominated)\n3.62 s"
    assert callouts["prox"].dominated
    assert callouts["vis+prox"].text == "Visibility + Proximity\n5.19 s, RF 0.943"
    assert callouts["full"].text == "Full\n5.24 s, LR 0.931"
    assert not callouts["full"].dominated
    assert sii_span_label(data.sii) == (
        "all $\\mathrm{SII}_{ij}<0$\n$-0.316$ to $-0.202$\nsubstitutable"
    )


def test_figure5_uses_canonical_labels_and_family_colors() -> None:
    fig = CostAccuracyParetoFigure().build()
    try:
        blob = _blob(fig)
        for family in FAMILY_PUBLICATION_ORDER:
            assert family_label(family) in blob
        for token in (
            "(a)",
            "(b)",
            "(c)",
            "Transition",
            "12.0 ms",
            "Similarity",
            "37.5 ms",
            "Transition + Similarity",
            "49.5 ms",
            "Visibility + Similarity",
            "1.61 s",
            "Proximity",
            "(dominated)",
            "3.62 s",
            "Full",
            "5.24 s, LR 0.931",
            "Visibility + Proximity",
            "5.19 s, RF 0.943",
            "Macro-F1",
            "Mean time per series (ms)",
            r"Shapley $\phi_i$ (Macro-F1)",
            r"$\mathrm{SII}_{ij}$ (Macro-F1)",
            r"95% CI, $B=1000$",
            "substitutable",
            "$-0.316$",
            "$-0.202$",
            "RF Pareto",
            "LR Pareto",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert fig.get_suptitle() in {"", None}

        phi_axis = fig.axes[1]
        colors = [
            patch.get_facecolor()
            for patch in phi_axis.patches
            if isinstance(patch, Rectangle) and patch.get_height() > 0
        ]
        # RF bars are the solid family-colored rectangles; LR bars are white.
        solid = [color for color in colors if color[0] < 0.99 or color[1] < 0.99]
        assert len(solid) == 4
        for family, rgba in zip(FAMILY_PUBLICATION_ORDER, solid):
            expected = matplotlib_color(FAMILY_COLORS[family])
            assert np.allclose(rgba[:3], expected[:3], atol=0.02)

        sii_axis = fig.axes[2]
        zero = [
            line
            for line in sii_axis.lines
            if len(line.get_xdata()) == 2 and np.allclose(line.get_xdata(), [0.0, 0.0])
        ]
        assert len(zero) == 1
        widths = [patch.get_width() for patch in sii_axis.patches if isinstance(patch, Rectangle)]
        assert widths
        assert max(widths) < 0.0
    finally:
        plt.close(fig)


def test_figure5_callouts_do_not_overlap() -> None:
    fig = CostAccuracyParetoFigure().build()
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            boxes = []
            texts = list(ax.texts)
            if ax.get_legend() is not None:
                texts.extend(ax.get_legend().get_texts())
                title = ax.get_legend().get_title()
                if title.get_text().strip():
                    texts.append(title)
            for text in texts:
                label = text.get_text().strip()
                if not label:
                    continue
                boxes.append((label.replace("\n", " "), text.get_window_extent(renderer)))
            for index, (left_label, left_box) in enumerate(boxes):
                for right_label, right_box in boxes[index + 1 :]:
                    assert not left_box.overlaps(right_box), f"{left_label!r} overlaps {right_label!r}"
    finally:
        plt.close(fig)


def test_figure5_pdf_is_vector(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_5.pdf"
    CostAccuracyParetoFigure().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 200.0
    assert height > 200.0


def matplotlib_color(hex_color: str) -> np.ndarray:
    """Convert ``#rrggbb`` to an RGB triple in ``[0, 1]``."""
    channel = hex_color.lstrip("#")
    return np.array([int(channel[index : index + 2], 16) / 255.0 for index in (0, 2, 4)])
