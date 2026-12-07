"""Lock the RQ3 manuscript to the causal-control tables and to Table 6."""

from __future__ import annotations

import csv
import re
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

_LATEX = Path("paper/latex")
_TABLES = Path("outputs/reports/rq3_causal_controls/tables")

_TABLE6_RF = {
    ("white_noise", "visibility"): "0.306",
    ("white_noise", "transition"): "0.456",
    ("white_noise", "proximity"): "0.506",
    ("white_noise", "similarity"): "0.388",
    ("white_noise", "full"): "0.300",
    ("arma_correlated", "visibility"): "0.650",
    ("arma_correlated", "transition"): "0.450",
    ("arma_correlated", "proximity"): "0.288",
    ("arma_correlated", "similarity"): "0.294",
    ("arma_correlated", "full"): "0.362",
    ("quasiperiodic", "visibility"): "0.925",
    ("quasiperiodic", "transition"): "0.762",
    ("quasiperiodic", "proximity"): "0.888",
    ("quasiperiodic", "similarity"): "0.638",
    ("quasiperiodic", "full"): "0.938",
    ("lorenz", "visibility"): "0.950",
    ("lorenz", "transition"): "0.688",
    ("lorenz", "proximity"): "0.950",
    ("lorenz", "similarity"): "0.988",
    ("lorenz", "full"): "1.000",
    ("rossler", "visibility"): "0.938",
    ("rossler", "transition"): "0.988",
    ("rossler", "proximity"): "0.912",
    ("rossler", "similarity"): "0.775",
    ("rossler", "full"): "0.975",
    ("henon", "visibility"): "1.000",
    ("henon", "transition"): "1.000",
    ("henon", "proximity"): "1.000",
    ("henon", "similarity"): "1.000",
    ("henon", "full"): "1.000",
    ("logistic", "visibility"): "1.000",
    ("logistic", "transition"): "1.000",
    ("logistic", "proximity"): "1.000",
    ("logistic", "similarity"): "1.000",
    ("logistic", "full"): "1.000",
}


def _load(name: str) -> list[dict[str, str]]:
    with (_TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _half_even(value: str, digits: int = 3) -> str:
    quantum = Decimal("1").scaleb(-digits)
    decimal_value = Decimal(format(float(value), "f"))
    return format(decimal_value.quantize(quantum, rounding=ROUND_HALF_EVEN), "f")


def _highlights(source: str) -> list[str]:
    block = source.split(r"\begin{highlights}")[-1].split(r"\end{highlights}")[0]
    if r"\begin{highlights}" not in source:
        block = source.split(r"\begin{itemize}")[1].split(r"\end{itemize}")[0]
    return [item.strip() for item in re.findall(r"\\item (.+)", block)]


def test_highlights_fit_the_elsevier_limit() -> None:
    main = (_LATEX / "main.tex").read_text(encoding="utf-8")
    standalone = (_LATEX / "highlights.tex").read_text(encoding="utf-8")
    main_items = _highlights(main)
    standalone_items = _highlights(standalone)
    assert main_items == standalone_items
    assert len(main_items) == 5
    assert all(len(item) <= 85 for item in main_items)


def test_table6_numeric_cells_are_unchanged() -> None:
    results = (_LATEX / "sections" / "04_results.tex").read_text(encoding="utf-8")
    panel = results.split("Panel B: Per-Regime")[1].split(r"\end{tabularx}")[0]
    assert r"$0.650$" in panel
    assert r"$0.938$" in panel
    assert r"$0.688$" in panel
    assert r"$1.000$" in panel
    assert "0.475" not in panel
    assert "0.442" not in panel


def test_headroom_identity_allows_a_negative_fraction() -> None:
    rows = _load("panel_b_headroom.csv")
    similarity = [
        row for row in rows if row["family"] == "similarity" and row["model"] == "random_forest"
    ][0]
    assert float(similarity["fraction_closed"]) < 0.0
    for row in rows:
        residual = float(row["f1_original"]) - float(row["delta_nl"]) - float(row["f1_iaaft"])
        assert abs(residual) < 1e-8
        headroom = 1.0 - float(row["f1_iaaft"])
        assert abs(headroom - float(row["headroom"])) < 1e-8
        if abs(headroom) > 1e-12:
            fraction = float(row["delta_nl"]) / headroom
            assert abs(fraction - float(row["fraction_closed"])) < 1e-8


def test_logloss_decomposition_telescopes() -> None:
    for row in _load("panel_b_logloss.csv"):
        rebuilt = (
            float(row["score_shuffled"])
            + float(row["delta_lin"])
            + float(row["delta_iaaft_ft"])
            + float(row["delta_nl"])
        )
        assert abs(rebuilt - float(row["score_original"])) < 1e-8
        assert abs(float(row["delta_T"]) - (float(row["score_original"]) - float(row["score_shuffled"]))) < 1e-8
        assert abs(float(row["delta_nl"]) - (float(row["score_original"]) - float(row["score_iaaft"]))) < 1e-8


def test_permutation_pvalues_are_right_tailed() -> None:
    rows = _load("permutation_summary.csv")
    assert len(rows) == 80
    for row in rows:
        expected = (1.0 + float(row["n_ge"])) / (float(row["n_permutations"]) + 1.0)
        assert abs(expected - float(row["p_right"])) < 1e-8
        assert int(row["n_permutations"]) == 500
    arma = [
        row
        for row in rows
        if row["regime"] == "arma_correlated"
        and row["family"] == "visibility"
        and row["model"] == "random_forest"
    ][0]
    prose = (_LATEX / "sections" / "04_results.tex").read_text(encoding="utf-8")
    assert r"Visibility $0.650$" in prose
    assert _half_even(arma["p_right"]) in prose or _half_even(arma["null_mean"]) in prose


def test_primary_cell_auroc_matches_table6() -> None:
    rows = _load("binary_auroc.csv")
    for (regime, family), printed in _TABLE6_RF.items():
        hit = [
            row
            for row in rows
            if row["regime"] == regime
            and row["family"] == family
            and row["model"] == "random_forest"
            and row["n_realizations"] == "20"
            and row["splitter"] == "stratified"
        ][0]
        assert _half_even(hit["auroc"]) == printed


def test_prose_quotes_the_control_tables() -> None:
    results = (_LATEX / "sections" / "04_results.tex").read_text(encoding="utf-8")
    discussion = (_LATEX / "sections" / "05_discussion.tex").read_text(encoding="utf-8")
    prose = results + "\n" + discussion
    auroc = _load("binary_auroc.csv")

    def shown(regime: str, family: str, n_realizations: str, splitter: str = "stratified") -> str:
        hit = [
            row
            for row in auroc
            if row["regime"] == regime
            and row["family"] == family
            and row["model"] == "random_forest"
            and row["n_realizations"] == n_realizations
            and row["splitter"] == splitter
        ][0]
        return _half_even(hit["auroc"])

    for token in (
        shown("quasiperiodic_bin", "full", "20"),
        shown("quasiperiodic_bin", "visibility", "20"),
        shown("quasiperiodic_endpoint", "full", "20"),
        shown("white_noise", "full", "60"),
        shown("arma_correlated", "visibility", "60"),
        shown("arma_correlated", "visibility", "20", "pair_grouped"),
        "0.658",
        "0.918",
        "0.239",
        "0.149",
        "0.693",
        "0.601",
    ):
        assert token in prose
    assert "Fig.~S11(b)" in discussion
    assert "archived evaluation tables" in discussion

    supplement = (_LATEX / "generated" / "table_s9.tex").read_text(encoding="utf-8")
    assert r"\label{tab:S9}" in supplement
    assert "0.475" in supplement
    assert "0.712" in supplement or "0.713" in supplement
    assert r"p_{\mathrm{right}}" in supplement
    assert "Eq.~(S34)" in supplement
