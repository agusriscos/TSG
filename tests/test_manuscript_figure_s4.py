"""Figure S4: Table S2 Panel A atoms, Figure 4(a) scale, vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from tsg.audit.manuscript_figure4 import InformationComplementarityFigure, default_tables_dir
from tsg.audit.manuscript_figure_s4 import (
    ManuscriptFigureS4,
    load_figure_s4_data,
    panel_note,
)

_PAIRS = (
    ("visibility", "proximity"),
    ("visibility", "transition"),
    ("visibility", "similarity"),
    ("proximity", "transition"),
    ("proximity", "similarity"),
    ("transition", "similarity"),
)
_BASELINE_ZERO = ("i", "j", "i", "j", "j", "i")
_DISCRETE_ZERO = ("j", "j", "j", "i", "i", "j")
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "fbm_antipersistent",
    "TODO",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_cache_matches_table_s2_panel_a_within_half_a_thousandth() -> None:
    data = load_figure_s4_data()
    assert [(atom.family_i, atom.family_j) for atom in data.baseline] == list(_PAIRS)
    assert [(atom.family_i, atom.family_j) for atom in data.discrete] == list(_PAIRS)
    assert tuple(atom.collapsed_side for atom in data.baseline) == _BASELINE_ZERO
    assert tuple(atom.collapsed_side for atom in data.discrete) == _DISCRETE_ZERO
    for atom in (*data.baseline, *data.discrete):
        total = atom.redundancy + atom.unique_i + atom.unique_j + atom.synergy
        assert abs(total - atom.mi_joint) < 1e-6
        assert min(atom.unique_i, atom.unique_j) <= 5e-4
    assert "2.465" in panel_note("baseline", data.baseline)
    assert "2.670" in panel_note("baseline", data.baseline)
    assert "inflated" in panel_note("discrete", data.discrete)


def test_discrete_joint_is_the_broja_global_joint() -> None:
    data = load_figure_s4_data()
    broja = pd.read_csv(default_tables_dir() / "b1_pid_broja.csv")
    global_rows = broja[
        (broja["scope"] == "global") & (broja["estimator"] == "broja")
    ]
    for atom in data.discrete:
        match = global_rows[
            (global_rows["family_i"] == atom.family_i)
            & (global_rows["family_j"] == atom.family_j)
        ]
        assert len(match) == 1
        assert atom.mi_joint == float(match.iloc[0]["mi_joint"])


def test_panel_scales_are_independent_and_panel_b_matches_figure4() -> None:
    fig4 = InformationComplementarityFigure().build()
    fig = ManuscriptFigureS4().build()
    try:
        baseline, discrete = fig.axes
        assert baseline.get_ylim() == (0.0, 3.45)
        assert discrete.get_ylim() == fig4.axes[0].get_ylim()
        assert baseline.get_ylim() != discrete.get_ylim()
        assert baseline.get_ylabel() == "Information (bits)"
        assert discrete.get_ylabel() == "Information (bits)"
        assert fig.get_suptitle() in {"", None}
    finally:
        plt.close(fig)
        plt.close(fig4)


def test_figure_s4_labels_and_no_text_overlap() -> None:
    fig = ManuscriptFigureS4().build()
    try:
        blob = _blob(fig)
        for token in (
            "(a)",
            "(b)",
            "Baseline MMI",
            "full descriptor space, OOF LR",
            "Discrete MMI",
            "3-bin PC1",
            "Redundancy $R$",
            "Unique $U_i$",
            "Unique $U_j$",
            "Synergy $S$",
            "Vis. = Visibility",
            "Prox. = Proximity",
            "Trans. = Transition",
            "Sim. = Similarity",
            r"one unique atom $=0$ in every pair",
            "$R=2.465",
            "2.670",
            r"$R$ and $S$ both inflated vs. BROJA",
            r"$U_i=0$",
            r"$U_j=0$",
            r"$\log_2 3$",
            "Vis.–Prox.",
            "Trans.–Sim.",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [
            (text.get_text(), text.get_window_extent(renderer))
            for text in fig.findobj(plt.Text)
            if text.get_text().strip() and text.get_visible()
        ]
        for index, (left_text, left_box) in enumerate(boxes):
            for right_text, right_box in boxes[index + 1 :]:
                overlap_x = min(left_box.x1, right_box.x1) - max(left_box.x0, right_box.x0)
                overlap_y = min(left_box.y1, right_box.y1) - max(left_box.y0, right_box.y0)
                assert overlap_x <= 1.5 or overlap_y <= 1.5, (
                    left_text,
                    right_text,
                    overlap_x,
                    overlap_y,
                )
    finally:
        plt.close(fig)


def test_figure_s4_pdf_is_vector(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_S4.pdf"
    ManuscriptFigureS4().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" not in raw
    assert b"DejaVuSans" in raw
    assert b"/Subtype /Type3" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > height
    assert 430.0 < width < 560.0
