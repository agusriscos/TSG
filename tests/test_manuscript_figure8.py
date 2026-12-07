"""Figure 8: cached RQ5 numbers, canonical labels, and a vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb

from tsg.audit.manuscript_figure8 import (
    _DISC_WHITE_ABOVE,
    _LR,
    _MODELS,
    _NOTE_GRAY,
    _N_DISPLAY,
    _PHASE_VIEWS,
    _RF,
    _SNR_DISPLAY,
    _SPEC,
    _THRESHOLD_METHODS,
    _TOPO,
    PhaseMapFigure,
    envelope_segments,
    format_disc,
    format_gap,
    format_stored_gap,
    format_macro_f1,
    format_macro_f1_cell,
    format_nan,
    format_rate_cell,
    format_signed_delta,
    format_slcc_note,
    load_figure8_data,
    load_matched_cardinality,
    model_name,
    view_color,
    view_name,
)
# Section 4.5 quotes. Similarity at N=500 stays at or below 0.733 RF, and
# reaches 0.900 RF at N=1500, SNR=10 dB. The N=1500 RF ablation gap is the
# difference of those printed scores.
_SECTION_45 = {
    ("similarity", _RF, 500, "10"): "0.733",
    ("similarity", _RF, 1500, "10"): "0.900",
    ("full", _RF, 1500, "10"): "0.909",
    ("full", _RF, 1000, "10"): "0.913",
    ("full", _LR, 1500, "20"): "0.909",
}
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "random_forest",
    "logistic",
    "topological_only",
    "spectral_only",
    "visibility",
    "proximity",
    "transition",
    "similarity",
    "nvg_c",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def _axis(fig: plt.Figure, gid: str) -> plt.Axes:
    matches = [ax for ax in fig.axes if ax.get_gid() == gid]
    assert len(matches) == 1, gid
    return matches[0]


def test_cached_numbers_match_section_45() -> None:
    data = load_figure8_data()
    for (view, model, n, snr), expected in _SECTION_45.items():
        cell = data.phase_cell(n, snr, view, model)
        assert format_macro_f1(cell.macro_f1) == expected

    clean = data.phase_cell(1500, "inf", _TOPO, _RF)
    noisy = data.phase_cell(1500, "0", _TOPO, _RF)
    clean_spec = data.phase_cell(1500, "inf", _SPEC, _RF)
    noisy_spec = data.phase_cell(1500, "0", _SPEC, _RF)
    assert format_gap(clean.macro_f1, clean_spec.macro_f1) == "+0.038"
    assert format_gap(noisy.macro_f1, noisy_spec.macro_f1) == "+0.173"
    for snr in _SNR_DISPLAY:
        topo = data.phase_cell(1500, snr, _TOPO, _RF)
        spec = data.phase_cell(1500, snr, _SPEC, _RF)
        assert Decimal_gt(topo.macro_f1, spec.macro_f1)

    for n in (500, 1000):
        for model in _MODELS:
            spec_snr = _first_below(data, n, _SPEC, model)
            topo_snr = _first_below(data, n, _TOPO, model)
            assert spec_snr is not None and topo_snr is not None
            assert _SNR_DISPLAY.index(spec_snr) < _SNR_DISPLAY.index(topo_snr)
            assert data.phase_cell(n, spec_snr, _TOPO, model).above_envelope

    for n in _N_DISPLAY:
        for snr in _SNR_DISPLAY:
            for family in ("visibility", "transition"):
                cell = data.disconnection_cell(n, snr, family)
                assert format_disc(cell.rate) == "0.000"
            assert format_nan(data.spectral_nan_cell(n, snr).rate) == "0.0000"
    ceiling = data.disconnection_cell(1500, "0", "proximity")
    assert format_disc(ceiling.rate) == "0.994"
    for n in _N_DISPLAY:
        for snr in ("10", "0"):
            assert format_disc(data.disconnection_cell(n, snr, "similarity").rate) == "1.000"

    short = [
        format_macro_f1(data.phase_cell(500, snr, "similarity", _RF).macro_f1)
        for snr in _SNR_DISPLAY
    ]
    assert max(short) == "0.733"
    assert all(not data.phase_cell(500, snr, "similarity", _RF).above_envelope for snr in _SNR_DISPLAY)


def Decimal_gt(left: str, right: str) -> bool:
    from decimal import Decimal

    return Decimal(left) > Decimal(right)


def _first_below(data, n: int, view: str, model: str) -> str | None:
    for snr in _SNR_DISPLAY:
        if not data.phase_cell(n, snr, view, model).above_envelope:
            return snr
    return None


def test_figure8_uses_canonical_labels_and_family_colors() -> None:
    data = load_figure8_data()
    fig = PhaseMapFigure(data).build()
    try:
        blob = _blob(fig)
        for token in (
            "(a)",
            "(b)",
            "(c)",
            "Visibility",
            "Proximity",
            "Transition",
            "Similarity",
            "Full",
            "RF",
            "RN",
            "kNN",
            "Correlation",
            "Segment",
            "Macro-F1",
            "Topological (10), RF",
            "Spectral (4), RF",
            "+0.038",
            "+0.173",
            "0.99",
            "1.00",
            "0.00",
            r"$r_{\mathrm{disc}}$",
            r"$r_{\mathrm{NaN}}^{(\mathrm{spec})} = 0.0000$",
            "Border:",
            r"$\geq 0.80$",
            "in all 12 cells",
            "Connected methods",
            "NVG, HVG, STN, OPN",
            "from 20 dB",
            "from 10 dB",
            r"$\infty$",
            r"$N=1500$",
            "0 dB:",
            r"$s_{\mathrm{LCC}} \geq 0.98$",
            r"$s_{\mathrm{LCC}} = 1.00$",
            r"$s_{\mathrm{LCC}}$: 0.02–0.04",
            r"$s_{\mathrm{LCC}} \geq 0.92$",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert "Connected families" not in blob
        assert "Thresholded families" not in blob
        assert fig.get_suptitle() in {"", None}
        gids = {ax.get_gid() for ax in fig.axes}
        assert f"phase-{_LR}-full" not in gids
        for family in ("visibility", "transition"):
            assert f"disc-{family}" not in gids

        for view in _PHASE_VIEWS:
            title = _axis(fig, f"phase-{_RF}-{view}").get_title()
            assert title == view_name(view)
            color = _axis(fig, f"phase-{_RF}-{view}").title.get_color()
            assert np.allclose(to_rgb(color), to_rgb(view_color(view)), atol=0.02)
        for family, method in _THRESHOLD_METHODS:
            disc = _axis(fig, f"disc-{method}")
            assert method in disc.get_title()
            assert np.allclose(to_rgb(disc.title.get_color()), to_rgb(view_color(family)), atol=0.02)
            note = format_slcc_note(
                [data.method_cell(n, "0", method).s_lcc for n in _N_DISPLAY]
            )
            note_text = next(text for text in disc.texts if text.get_text() == note)
            assert note_text.get_color() == _NOTE_GRAY
            if method == "RN":
                label = next(text for text in disc.texts if text.get_text() == "0 dB:")
                assert label.get_color() == note_text.get_color()
                assert label.get_position()[1] == note_text.get_position()[1]

        for view in _PHASE_VIEWS:
            ax = _axis(fig, f"phase-{_RF}-{view}")
            labels = {text.get_text() for text in ax.texts}
            mask_rows = []
            for n in _N_DISPLAY:
                mask_rows.append(
                    [
                        data.phase_cell(n, snr, view, _RF).above_envelope
                        for snr in _SNR_DISPLAY
                    ]
                )
            mask = np.asarray(mask_rows, dtype=bool)
            collections = [c for c in ax.collections if isinstance(c, LineCollection)]
            expected = envelope_segments(mask)
            if expected:
                assert len(collections) == 2
                assert len(collections[0].get_segments()) == len(expected)
                assert len(collections[1].get_segments()) == len(expected)
                assert collections[0].get_linewidths()[0] > collections[1].get_linewidths()[0]
            else:
                assert collections == []
            for n in _N_DISPLAY:
                for snr in _SNR_DISPLAY:
                    printed = format_macro_f1_cell(data.phase_cell(n, snr, view, _RF).macro_f1)
                    assert printed in labels
        for _family, method in _THRESHOLD_METHODS:
            ax = _axis(fig, f"disc-{method}")
            labels = {text.get_text() for text in ax.texts}
            for n in _N_DISPLAY:
                for snr in _SNR_DISPLAY:
                    cell = data.method_cell(n, snr, method)
                    printed = format_rate_cell(cell.rate)
                    assert printed in labels
                    matches = [text for text in ax.texts if text.get_text() == printed]
                    assert matches
                    assert matches[0].get_fontweight() in {"normal", "regular"}
                    dark = float(cell.rate) < _DISC_WHITE_ABOVE
                    color = matches[0].get_color()
                    if dark:
                        assert color == "#111111"
                    else:
                        assert color == "white"
        assert model_name(_RF) == "RF"
        assert model_name(_LR) == "LR"
    finally:
        plt.close(fig)


def Decimal_cmp(token: str):
    from decimal import Decimal

    return Decimal(token)


def test_figure8_labels_do_not_overlap() -> None:
    fig = PhaseMapFigure().build()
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
                        f"{left_label!r} overlaps {right_label!r} on {ax.get_gid()}"
                    )
    finally:
        plt.close(fig)


def test_figure8_pdf_is_vector(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_8.pdf"
    PhaseMapFigure().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert width > 200.0
    assert height > 200.0


def test_signed_delta_matches_printed_scores() -> None:
    data = load_figure8_data()
    # Full matrix: one-shot rounding of the exact LR-RF gap (Section 4.5).
    assert format_signed_delta(
        data.phase_cell(500, "0", "full", _LR).macro_f1,
        data.phase_cell(500, "0", "full", _RF).macro_f1,
    ) == "+.01"
    assert format_signed_delta(
        data.phase_cell(1000, "0", "full", _LR).macro_f1,
        data.phase_cell(1000, "0", "full", _RF).macro_f1,
    ) == "+.02"
    assert format_signed_delta(
        data.phase_cell(1500, "inf", "full", _LR).macro_f1,
        data.phase_cell(1500, "inf", "full", _RF).macro_f1,
    ) == ".00"
    assert format_signed_delta(
        data.phase_cell(500, "20", "full", _LR).macro_f1,
        data.phase_cell(500, "20", "full", _RF).macro_f1,
    ) == "-.04"
    noisy = format_signed_delta(
        data.phase_cell(500, "10", "full", _LR).macro_f1,
        data.phase_cell(500, "10", "full", _RF).macro_f1,
    )
    assert noisy.startswith("-")
    assert format_slcc_note(["0.976", "0.989", "0.993"]) == r"$s_{\mathrm{LCC}} \geq 0.98$"
    assert format_slcc_note(["1.000", "1.000", "1.000"]) == r"$s_{\mathrm{LCC}} = 1.00$"
    assert format_slcc_note(["0.040", "0.020", "0.027"]) == r"$s_{\mathrm{LCC}}$: 0.02–0.04"
    assert format_slcc_note(["0.920", "0.980", "0.987"]) == r"$s_{\mathrm{LCC}} \geq 0.92$"


def test_figure_s9_labels_lr_and_signed_gap() -> None:
    from tsg.audit.manuscript_figure8 import verify_figure_s9_numerics

    data = load_figure8_data()
    changed = verify_figure_s9_numerics(data)
    assert any("Full N=500 SNR=20" in line for line in changed)
    assert data.phase_cell(1000, "10", "visibility", _LR).above_envelope
    assert data.phase_cell(1000, "20", "proximity", _LR).above_envelope
    fig = PhaseMapFigure(data).build_supplement()
    try:
        blob = _blob(fig)
        for token in ("(a)", "(b)", "Visibility", "Full", "Macro-F1", r"$\Delta$F1", "+.02", "-.14", "-.04"):
            assert token in blob, token
        assert fig.get_suptitle() in {"", None}
        assert f"phase-{_RF}-full" not in {ax.get_gid() for ax in fig.axes}
        for view in _PHASE_VIEWS:
            ax = _axis(fig, f"supp-delta-{view}")
            labels = {text.get_text() for text in ax.texts}
            for n in _N_DISPLAY:
                for snr in _SNR_DISPLAY:
                    printed = format_signed_delta(
                        data.phase_cell(n, snr, view, _LR).macro_f1,
                        data.phase_cell(n, snr, view, _RF).macro_f1,
                    )
                    assert printed in labels
        # Visibility N=1000 / SNR=10 dB is on the Table-S4 0.800 border.
        vis = _axis(fig, f"supp-phase-{_LR}-visibility")
        collections = [c for c in vis.collections if isinstance(c, LineCollection)]
        assert len(collections) == 2
        lr = _axis(fig, f"supp-phase-{_LR}-full")
        collections = [c for c in lr.collections if isinstance(c, LineCollection)]
        assert len(collections) == 2
    finally:
        plt.close(fig)


def test_results_section_includes_figure8() -> None:
    tex = Path("paper/latex/sections/04_results.tex").read_text(encoding="utf-8")
    protocols = Path("paper/latex/sections/03_protocols.tex").read_text(encoding="utf-8")
    discussion = Path("paper/latex/sections/05_discussion.tex").read_text(encoding="utf-8")
    supplement = Path("paper/latex/supplementary.tex").read_text(encoding="utf-8")
    assert r"\includegraphics[width=\textwidth]{figures/Figure_8.pdf}" in tex
    assert r"\label{fig:phase}" in tex
    assert "sec:res-rq5" in tex
    assert "Fig.~S9" in tex
    assert "Family-level OR" not in tex
    assert "union dip" not in discussion
    assert "per-series union" not in discussion
    assert "family heat map" not in protocols
    assert r"\label{fig:S9}" in supplement
    assert "Figure_S9.pdf" in supplement
    assert "per-series OR" not in supplement


def test_stored_topo4_gap_matches_table_s8() -> None:
    loaded = load_matched_cardinality(
        Path("outputs/reports/rq5_causal_controls/tables/control2_summary.csv")
    )
    clean = next(
        cell
        for cell in loaded
        if cell.n == 1500 and cell.snr == "inf" and cell.group == "Full" and cell.model == _RF
    )
    noisy = next(
        cell
        for cell in loaded
        if cell.n == 1500 and cell.snr == "0" and cell.group == "Full" and cell.model == _RF
    )
    assert format_stored_gap(clean.gap) == "+0.019"
    assert format_stored_gap(noisy.gap) == "+0.113"
    data = load_figure8_data(
        matched_csv=Path("outputs/reports/rq5_causal_controls/tables/control2_summary.csv")
    )
    fig = PhaseMapFigure(data).build()
    try:
        note = next(text.get_text() for text in _axis(fig, "ablation-1500").texts if "Topo-10" in text.get_text())
        assert "Topo-10: +0.038" in note
        assert "+0.173" in note
        assert "Topo-4:  +0.019" in note
        assert "+0.113" in note
        assert "RF gap" not in note
        crowded = _axis(fig, "ablation-1000")
        spectral = [line for line in crowded.get_lines() if line.get_color() == "#a34536"]
        diamond = [line for line in crowded.get_lines() if line.get_color() == "#5c4d8a"]
        assert len(spectral) == 1 and len(diamond) == 1
        assert spectral[0].get_zorder() > diamond[0].get_zorder()
    finally:
        plt.close(fig)


def test_topo4_band_reads_the_control_csv(tmp_path: Path) -> None:
    path = tmp_path / "control2_summary.csv"
    medians = {"inf": "0.910", "20": "0.880", "10": "0.840", "0": "0.700"}
    lines = ["N,SNR,group,model,topo4_median,topo4_q25,topo4_q75,canonical_macro_f1"]
    for snr, median in medians.items():
        lines.append(f"1500,{snr},Full,random_forest,{median},0.600,0.950,0.500")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded = load_matched_cardinality(path)
    assert len(loaded) == 4
    clean = next(cell for cell in loaded if cell.snr == "inf")
    assert clean.median == "0.910"
    data = replace(load_figure8_data(), matched=loaded)
    fig = PhaseMapFigure(data).build()
    try:
        assert "Topo-4 median (IQR), RF" in _blob(fig)
        ax = _axis(fig, "ablation-1500")
        band = [line for line in ax.get_lines() if line.get_color() == "#5c4d8a"]
        assert len(band) == 1
        assert np.allclose(band[0].get_ydata(), [0.910, 0.880, 0.840, 0.700])
        assert band[0].get_markeredgewidth() == 0.6
        spectral = [line for line in ax.get_lines() if line.get_color() == "#a34536"]
        assert len(spectral) == 1
        assert spectral[0].get_markeredgewidth() == 0.6
    finally:
        plt.close(fig)
