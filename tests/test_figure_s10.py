"""Figure S10 reads the causal-control tables without refitting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tsg.audit.manuscript_figure_s10 import (
    CorrelationPoint,
    FamilyPoint,
    GapPoint,
    build_figure_s10,
    load_correlation_points,
    load_family_points,
    load_gap_points,
)

_SNR = ("inf", "20", "10", "0")


def _synthetic() -> tuple[tuple[GapPoint, ...], tuple[FamilyPoint, ...], tuple[CorrelationPoint, ...]]:
    gaps = []
    for snr_index, snr in enumerate(_SNR):
        gaps.append(GapPoint(snr, "A", "random_forest", 0.10 + 0.01 * snr_index))
        gaps.append(GapPoint(snr, "A", "logistic", 0.20))
        gaps.append(GapPoint(snr, "B", "random_forest", -0.05))
        gaps.append(GapPoint(snr, "B", "logistic", 0.04))
        gaps.append(GapPoint(snr, "kNN", "random_forest", 0.25 - 0.10 * snr_index))
    families = []
    for snr in _SNR:
        for group in ("A1_visibility", "A2_transition"):
            for model in ("random_forest", "logistic"):
                families.append(FamilyPoint(snr, group, model, 0.70, 0.40))
    correlations = []
    for n in (500, 1000, 1500):
        for snr_index, snr in enumerate(_SNR):
            correlations.append(
                CorrelationPoint(n, snr, 1.0 - 0.1 * snr_index, 0.9 - 0.1 * snr_index, 0.4 - 0.1 * snr_index)
            )
    return tuple(gaps), tuple(families), tuple(correlations)


def test_figure_s10_draws_the_three_controls() -> None:
    gaps, families, correlations = _synthetic()
    figure = build_figure_s10(gaps, families, correlations)
    try:
        line = next(artist for artist in figure.findobj(plt.Line2D) if artist.get_gid() == "gap-A-random_forest")
        assert np.allclose(line.get_ydata(), [0.10, 0.11, 0.12, 0.13])
        knn = next(artist for artist in figure.findobj(plt.Line2D) if artist.get_gid() == "gap-kNN-random_forest")
        assert np.allclose(knn.get_ydata(), [0.25, 0.15, 0.05, -0.05])
        topo = next(
            artist
            for artist in figure.findobj(plt.Line2D)
            if artist.get_gid() == "family-A1_visibility-random_forest-topo2"
        )
        assert np.allclose(topo.get_ydata(), [0.70, 0.70, 0.70, 0.70])
        rho = next(artist for artist in figure.findobj(plt.Line2D) if artist.get_gid() == "rho-max")
        assert np.allclose(rho.get_ydata(), [1.0, 0.9, 0.8, 0.7])
        assert figure.findobj(lambda artist: getattr(artist, "get_gid", lambda: None)() == "s10-gaps")
        labels = [text.get_text() for text in figure.findobj(plt.Text)]
        assert "Topo-2, RF" in labels
        assert "Spectral-2, RF" in labels
        assert "Topo-2, LR" in labels
        assert "Spectral-2, LR" in labels
        assert labels.count("chance = 0.125") == 2
        assert not figure.findobj(lambda artist: getattr(artist, "get_gid", lambda: None)() == "gap-kNN-logistic")
        assert "Correlation (left)" in labels
        assert "Mean edge density (right)" in labels
    finally:
        plt.close(figure)


def test_figure_s10_reads_the_control_tables() -> None:
    tables = Path("outputs/reports/rq5_causal_controls/tables")
    gaps = load_gap_points(tables)
    families = load_family_points(tables)
    correlations = load_correlation_points(tables)
    group_a = next(point for point in gaps if point.group == "A" and point.model == "random_forest" and point.snr == "0")
    group_a_clean = next(point for point in gaps if point.group == "A" and point.model == "random_forest" and point.snr == "inf")
    assert group_a.gap > group_a_clean.gap
    visibility = next(
        point
        for point in families
        if point.group == "A1_visibility" and point.model == "random_forest" and point.snr == "0"
    )
    assert visibility.spectral2 < visibility.topo2
    zero = next(point for point in correlations if point.n == 1500 and point.snr == "0")
    assert zero.rho_max == 0.5
    assert zero.density < 0.01
    assert np.isfinite(visibility.topo2_q25) and visibility.topo2_q25 <= visibility.topo2
    assert visibility.pct_above == 100.0
    transition = [
        point
        for point in families
        if point.group == "A2_transition" and point.model == "random_forest"
    ]
    assert [point.pct_above for point in transition] == [0.0, 0.0, 0.0, 0.0]
    figure = build_figure_s10(gaps, families, correlations)
    try:
        labels = [text.get_text() for text in figure.findobj(plt.Text)]
        assert "100% > Spec-2 (0 dB)" in labels
        assert "0% > Spec-2 (RF, all SNR)" in labels
        assert r"$N \in \{500, 1000, 1500\}$ curves overlap" in labels
        assert any("density = 0.001" in label for label in labels)
        assert figure.findobj(lambda artist: getattr(artist, "get_gid", lambda: None)() == "family-A1_visibility-iqr")
    finally:
        plt.close(figure)
