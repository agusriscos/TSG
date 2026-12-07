"""Figure 4: cached RQ2 numbers, canonical labels, and a vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tsg.audit.manuscript_figure4 import (
    InformationComplementarityFigure,
    facet_callout,
    load_figure4_data,
    omega_display_rows,
    one_vs_rest_broja,
    pairwise_scope_frame,
    unique_information_range,
)
from tsg.audit.publication_labels import (
    FAMILY_PUBLICATION_ORDER,
    REGIME_PUBLICATION_ORDER,
    family_label,
    regime_label,
)

_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "fbm_antipersistent",
    "fbm_persistent",
    "logistic_weak",
    "regime_switching",
    "chaotic_flows",
    "discrete_maps",
    "structured_other",
    "redundancia",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_cached_rq2_numbers_match_section_42() -> None:
    data = load_figure4_data()
    global_pairs = pairwise_scope_frame(data.pid, "global")
    uniques = np.concatenate(
        [
            global_pairs["unique_i"].to_numpy(dtype=float),
            global_pairs["unique_j"].to_numpy(dtype=float),
        ]
    )
    assert round(float(uniques.min()), 3) == 0.119
    vis_prox = global_pairs[
        (global_pairs["family_i"] == "visibility")
        & (global_pairs["family_j"] == "proximity")
    ].iloc[0]
    vis_trans = global_pairs[
        (global_pairs["family_i"] == "visibility")
        & (global_pairs["family_j"] == "transition")
    ].iloc[0]
    assert round(float(vis_prox["mi_joint"]), 3) == 1.945
    assert round(float(vis_trans["redundancy"]), 3) == 1.037

    chaotic = pairwise_scope_frame(data.pid, "chaotic_flows")
    assert facet_callout("chaotic_flows", chaotic) == "Prox.–Sim.\n0.372 of 0.812"
    structured = pairwise_scope_frame(data.pid, "structured_other")
    assert facet_callout("structured_other", structured) == r"$n=40$ (at null)"

    rest = one_vs_rest_broja(data.one_vs_rest)
    assert unique_information_range(rest) == "0.526–0.596"
    assert list(rest["family"]) == list(FAMILY_PUBLICATION_ORDER)

    rows = omega_display_rows(data.omega)
    by_label = {row.label: row for row in rows}
    assert by_label["Global"].callout == "+0.459"
    assert by_label["Stochastic"].callout == "+2.065"
    assert by_label["Antipersistent fBm"].callout == "+0.503"
    assert round(by_label["Global"].ci_low, 3) == 0.309
    assert float(f"{by_label['Global'].ci_high:.3f}") == 0.635
    assert round(by_label["Stochastic"].ci_low, 3) == 1.632
    assert round(by_label["Stochastic"].ci_high, 3) == 2.482
    assert round(by_label["Chaotic flows"].omega_bits, 3) == 0.001
    assert round(by_label["Structured/nonstationary"].omega_bits, 3) == 0.001
    significant = [row.label for row in rows if row.significant]
    assert significant == [
        "Global",
        "Stochastic",
        "Discrete maps",
        "Antipersistent fBm",
    ]
    assert [row.label for row in rows if row.label in {
        regime_label(regime) for regime in REGIME_PUBLICATION_ORDER
    }] == [regime_label(regime) for regime in REGIME_PUBLICATION_ORDER]


def test_figure4_uses_canonical_labels_and_section_numbers() -> None:
    fig = InformationComplementarityFigure().build()
    try:
        blob = _blob(fig)
        for family in FAMILY_PUBLICATION_ORDER:
            assert family_label(family) in blob
        for regime in REGIME_PUBLICATION_ORDER:
            assert regime_label(regime) in blob
        for token in (
            "(a)",
            "(b)",
            "(c)",
            "Global",
            "Stochastic",
            "Chaotic flows",
            "Discrete maps",
            "Structured/",
            "nonstationary",
            "0.372 of 0.812",
            r"$n=40$ (at null)",
            "0.526–0.596",
            "+0.459",
            "+2.065",
            "+0.503",
            "Synergy-dominated",
            "Redundancy-dominated",
            r"$\Omega<0$",
            r"$\Omega>0$",
            r"$p_{\mathrm{holm}}<0.05$",
            "B=1000",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert fig.get_suptitle() in {"", None}
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for label in fig.axes[0].get_xticklabels():
            assert label.get_clip_on() is False
            probe = fig.text(0, 0, label.get_text(), fontsize=5.5, fontfamily="DejaVu Sans")
            full_width = probe.get_window_extent(renderer).width
            probe.remove()
            extent = label.get_window_extent(renderer)
            long_side = max(extent.width, extent.height)
            assert long_side > 0.9 * full_width, (label.get_text(), long_side, full_width)
        starred = [
            line
            for line in fig.axes[-1].lines
            if line.get_marker() == "*"
        ]
        assert len(starred) == 1
        assert len(starred[0].get_xdata()) == 4
    finally:
        plt.close(fig)


def test_figure4_pdf_is_vector(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_4.pdf"
    InformationComplementarityFigure().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 200.0
    assert height > width
