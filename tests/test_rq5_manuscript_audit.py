"""Check the RQ5 manuscript against the causal-control tables."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from tsg.audit.rq5_causal_controls import round_half_up

_LATEX = Path("paper/latex")
_TABLES = Path("outputs/reports/rq5_causal_controls/tables")


def _load(name: str) -> list[dict[str, str]]:
    with (_TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _signed(value: str) -> str:
    text = round_half_up(float(value), 3)
    return text if text.startswith("-") else f"+{text}"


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
    assert main_items[0] == (
        "Noise decouples visibility spectral decay from thresholded algebraic disconnection."
    )


def test_abstract_stays_within_one_paragraph_budget() -> None:
    main = (_LATEX / "main.tex").read_text(encoding="utf-8")
    body = main.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].strip()
    assert body.count("\n\n") == 0
    assert 265 <= len(body.split()) <= 280
    assert r"\cite" not in body
    assert "dynamical regimes" in body


def test_new_scores_match_the_causal_control_tables() -> None:
    results = (_LATEX / "sections" / "04_results.tex").read_text(encoding="utf-8")
    discussion = (_LATEX / "sections" / "05_discussion.tex").read_text(encoding="utf-8")
    prose = results + "\n" + discussion
    summary = _load("control2_summary.csv")

    def gap(group: str, model: str, snr: str, field: str = "gap_median") -> str:
        row = next(
            item
            for item in summary
            if item["N"] == "1500" and item["group"] == group and item["model"] == model and item["SNR"] == snr
        )
        return _signed(row[field])

    expected = [
        gap("Full", "random_forest", "inf"),
        gap("Full", "random_forest", "0"),
        gap("Full", "random_forest", "inf", "gap_canonical"),
        gap("Full", "random_forest", "0", "gap_canonical"),
        gap("Full", "logistic", "inf"),
        gap("Full", "logistic", "0"),
        gap("A", "random_forest", "inf"),
        gap("A", "random_forest", "10"),
        gap("A", "random_forest", "0"),
        gap("B", "random_forest", "inf"),
        gap("B", "random_forest", "0"),
    ]
    missing = [item for item in expected if item not in prose]
    assert missing == []

    families = _load("groupA_diag_family_gaps.csv")
    visibility = next(
        item
        for item in families
        if item["N"] == "1500"
        and item["group"] == "A1_visibility"
        and item["model"] == "random_forest"
        and item["SNR"] == "0"
    )
    transition = next(
        item
        for item in families
        if item["N"] == "1500"
        and item["group"] == "A2_transition"
        and item["model"] == "random_forest"
        and item["SNR"] == "0"
    )
    assert round_half_up(float(visibility["spectral2"]), 3) in prose
    assert round_half_up(float(visibility["lambda_max_only"]), 3) in prose
    assert round_half_up(float(transition["topo_all"]), 3) in prose
    assert round_half_up(float(transition["spectral2"]), 3) in prose
    assert transition["topo2_n_pairs"] == "21"
    assert "21" in prose

    correlation = _load("control3_correlation_bound.csv")
    primary = next(item for item in correlation if item["N"] == "1500" and item["SNR"] == "0")
    clean = next(item for item in correlation if item["N"] == "1500" and item["SNR"] == "inf")
    assert round_half_up(float(primary["rho_max"]), 3) in prose
    assert round_half_up(float(primary["empirical_p95"]), 3) in prose
    assert round_half_up(float(primary["mean_edge_density"]), 3) in prose
    assert round_half_up(float(clean["mean_edge_density"]), 3) in prose

    eigenvalues = _load("groupA_diag_eigenvalue_regime_medians.csv")

    def median(method: str, descriptor: str, snr: str) -> str:
        row = next(
            item
            for item in eigenvalues
            if item["N"] == "1500"
            and item["method"] == method
            and item["descriptor"] == descriptor
            and item["regime"] == "lorenz"
            and item["SNR"] == snr
        )
        return round_half_up(float(row["median"]), 3)

    for value in (
        median("NVG", "lambda_max", "inf"),
        median("NVG", "lambda_max", "10"),
        median("NVG", "lambda_max", "0"),
        median("STN", "lambda2_g", "inf"),
        median("STN", "lambda2_g", "0"),
        median("OPN", "lambda2_g", "inf"),
        median("OPN", "lambda2_g", "0"),
    ):
        assert value in discussion

    assert "variance $\\le 10^{-12}$" in discussion
    assert "non-finite" in discussion


def test_group_b_plus_is_not_named() -> None:
    for path in _LATEX.rglob("*.tex"):
        text = path.read_text(encoding="utf-8")
        assert "Group~B$+$" not in text
        assert "Group B+" not in text


def test_short_length_matched_gaps_match_panel_a() -> None:
    results = (_LATEX / "sections" / "04_results.tex").read_text(encoding="utf-8")
    summary = _load("control2_summary.csv")
    for length, snr in (("1000", "20"), ("500", "10"), ("500", "0"), ("1000", "0")):
        row = next(
            item
            for item in summary
            if item["N"] == length
            and item["group"] == "Full"
            and item["model"] == "random_forest"
            and item["SNR"] == snr
        )
        assert _signed(row["gap_median"]) in results


def test_table_s8_lists_group_a_and_panel_e() -> None:
    supplement = (_LATEX / "supplementary.tex").read_text(encoding="utf-8")
    panel_b = supplement.split(r"\textit{Panel B: Group A", 1)[1].split(r"\textit{Panel C:", 1)[0]
    panel_e = supplement.split(r"\textit{Panel E1:", 1)[1]
    topo_pairs = {
        (row["SNR"], row["model"]): row
        for row in _load("groupA_diag_topo2_summary.csv")
        if row["N"] == "1500" and row["group"] == "A"
    }
    spectra = {
        (row["SNR"], row["model"], row["view"]): row
        for row in _load("groupA_diag_spectral_decomposition.csv")
        if row["N"] == "1500" and row["group"] == "A"
    }
    blocks = {
        (row["SNR"], row["model"], row["view"]): row
        for row in _load("control1_stratified.csv")
        if row["N"] == "1500" and row["group"] == "A"
    }
    for snr in ("inf", "20", "10", "0"):
        for model, label in (("random_forest", "RF"), ("logistic", "LR")):
            pairs = topo_pairs[(snr, model)]
            topo_all = blocks[(snr, model, "topological_only")]
            lam = spectra[(snr, model, "lambda2_g_only")]
            lam_max = spectra[(snr, model, "lambda_max_only")]
            snr_tex = r"$\infty$" if snr == "inf" else f"${snr}$"
            row = (
                f"{snr_tex} & Group A & {label} & "
                f"{round_half_up(float(topo_all['macro_f1_mean']), 3)} & "
                f"{round_half_up(float(pairs['topo2_median']), 3)} & "
                f"{round_half_up(float(pairs['canonical_macro_f1']), 3)} & "
                f"{round_half_up(float(pairs['spectral2_macro_f1']), 3)} & "
                f"{round_half_up(float(lam['macro_f1_mean']), 3)} & "
                f"{round_half_up(float(lam_max['macro_f1_mean']), 3)} & "
                f"${_signed(pairs['gap_median'])}$ & "
                f"{round_half_up(float(pairs['pct_pairs_gt_spectral2']), 1)} & "
                f"{pairs['n_pairs']}"
            )
            assert row in panel_b
    assert r"A priori" in panel_b
    assert r"$\{\bar{C},H_{k}\}$" in panel_b

    knn = {
        (row["SNR"], row["model"], row["view"]): row
        for row in _load("control1_stratified.csv")
        if row["N"] == "1500" and row["group"] == "kNN"
    }
    for snr in ("inf", "20", "10", "0"):
        for model, label in (("random_forest", "RF"), ("logistic", "LR")):
            topo = knn[(snr, model, "topological_only")]
            spec = knn[(snr, model, "spectral_only")]
            gap = float(topo["macro_f1_mean"]) - float(spec["macro_f1_mean"])
            snr_tex = r"$\infty$" if snr == "inf" else f"${snr}$"
            row = (
                f"{snr_tex} & {label} & "
                f"{round_half_up(float(topo['macro_f1_mean']), 3)} & "
                f"{round_half_up(float(spec['macro_f1_mean']), 3)} & "
                f"${_signed(str(gap))}$ & {topo['n_features_clean']}"
            )
            assert row in panel_e
    assert "10" in panel_e and "8" in panel_e

    sub = {
        (row["SNR"], row["variant"]): row
        for row in _load("control1_spectral_subablation.csv")
        if row["N"] == "1500" and row["group"] == "B" and row["model"] == "random_forest"
    }
    for snr in ("inf", "20", "10", "0"):
        full = sub[(snr, "spectral_4")]
        without = sub[(snr, "spectral_3_no_lambda2_g")]
        only = sub[(snr, "spectral_only_lambda2_g")]
        snr_tex = r"$\infty$" if snr == "inf" else f"${snr}$"
        row = (
            f"{snr_tex} & {round_half_up(float(full['macro_f1_mean']), 3)} & "
            f"{round_half_up(float(without['macro_f1_mean']), 3)} & "
            f"{round_half_up(float(only['macro_f1_mean']), 3)} & "
            f"{only['n_features_clean']}"
        )
        assert row in panel_e
