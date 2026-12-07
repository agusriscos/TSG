"""Lock the Wave-1 supplementary tables to the control CSVs."""

from __future__ import annotations

from pathlib import Path

_LATEX = Path("paper/latex")


def test_wave1_tables_carry_the_checkpoint_numbers() -> None:
    tau = (_LATEX / "generated" / "table_s11_tau.tex").read_text(encoding="utf-8")
    decimation = (_LATEX / "generated" / "table_s12_decimation.tex").read_text(encoding="utf-8")
    state = (_LATEX / "generated" / "table_s10_state27.tex").read_text(encoding="utf-8")
    timing = (_LATEX / "generated" / "table_s13_timing.tex").read_text(encoding="utf-8")
    paired = (_LATEX / "generated" / "table_s5_paired.tex").read_text(encoding="utf-8")
    supplementary = (_LATEX / "supplementary.tex").read_text(encoding="utf-8")

    assert "0.0491 & 0.0195 & 0.840 & 0.00169" in tau
    assert "average mutual information" in tau
    assert "mean absolute mutual information" not in tau
    assert "0.825" in tau
    assert "0.688" in tau
    assert r"$-$0.477" in decimation
    assert r"$-$0.590" in decimation
    assert r"$-$0.519" in decimation
    assert "Sum-normalized" in decimation
    assert "Topo./dir." in decimation
    assert "halves the spectral LR loss" in decimation
    assert "Transition & 0.013 & 0.0085 & 0.020 & 0.178 & 0.178" in state
    assert "Family & Visibility" in timing
    assert "98.5" in timing
    assert "54.8" in timing
    assert r" & {-}{-} & {-}{-} \\" in timing
    assert "strictly below zero" in paired
    assert supplementary.index("table_s5_paired.tex") < supplementary.index(r"Panel C: Regularized Gaussian")
    assert supplementary.index("table_s5_paired.tex") < supplementary.index(r"\label{tab:S6}")
    for name in (
        "table_s5_paired.tex",
        "table_s10_state27.tex",
        "table_s11_tau.tex",
        "table_s12_decimation.tex",
        "table_s13_timing.tex",
    ):
        assert name in supplementary
    assert "Tables~\\ref{tab:S3}--\\ref{tab:S13}" in supplementary
    assert "decimation with interpolation are purely deterministic" in supplementary
