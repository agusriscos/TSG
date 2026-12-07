"""Write the Wave-1 control tables for the supplementary manuscript.

Numbers are read from ``outputs/controls_final`` and rounded half away
from zero. The script does not refit models or touch the primary cache.
"""

from __future__ import annotations

import logging
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_CONTROLS = _ROOT / "outputs" / "controls_final"
_OUT = _ROOT / "paper" / "latex" / "generated"


def _round(value: float, digits: int) -> str:
    quantum = Decimal("1").scaleb(-digits)
    decimal_value = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    return format(decimal_value, f".{digits}f")


def _signed(value: float, digits: int) -> str:
    text = _round(abs(value), digits)
    if value < 0:
        return f"$-${text}"
    return text


def _p(value: float) -> str:
    if value < 1e-3:
        mantissa = Decimal(str(value)).scaleb(-Decimal(str(value)).adjusted())
        shown = mantissa.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        exponent = Decimal(str(value)).adjusted()
        return f"${shown}\\times 10^{{{exponent}}}$"
    if value < 1e-2:
        return _round(value, 5)
    return _round(value, 3)


def _sii_block(frame: pd.DataFrame, cell: str) -> str:
    order = [
        ("sii_vis+prox", "Visibility--Proximity"),
        ("sii_vis+trans", "Visibility--Transition"),
        ("sii_vis+sim", "Visibility--Similarity"),
        ("sii_prox+trans", "Proximity--Transition"),
        ("sii_prox+sim", "Proximity--Similarity"),
        ("sii_trans+sim", "Transition--Similarity"),
    ]
    lines = []
    for key, label in order:
        cells = []
        for quantity in ("macro_f1", "neg_logloss"):
            for model in ("random_forest", "logistic"):
                row = frame.loc[
                    (frame["cell"] == cell)
                    & (frame["quantity_name"] == quantity)
                    & (frame["model"] == model)
                    & (frame["quantity_key"] == key)
                ].iloc[0]
                cells.append(
                    rf"\siicell{{{_round(float(row.point), 3)}}}"
                    rf"{{{_round(float(row.ci_low), 3)}}}"
                    rf"{{{_round(float(row.ci_high), 3)}}}"
                )
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def write_paired_sii(path: Path) -> None:
    frame = pd.read_csv(_CONTROLS / "oof_bootstrap" / "tables" / "oof_paired_sii.csv")
    body = r"""
\begin{table}[pos=htbp]
\centering
\parbox{\tblwidth}{\rightskip=0pt\sffamily\small\textbf{\color{scolor}Table~S5 (continued)}\par\vskip2pt}
\vspace{0.35em}
{\scriptsize
\renewcommand{\arraystretch}{0.96}%
\setlength{\tabcolsep}{2.5pt}%
\newcommand{\siicell}[3]{\makecell[c]{$#1$\\$[#2,\,#3]$}}%
{\raggedright\textit{Panel B (paired OOF): $\mathrm{SII}_{ij}$ with stratified trajectory bootstrap intervals ($B=1000$, $\mathrm{SNR}=20\,\mathrm{dB}$)}\par}
\vspace{0.2em}
{\raggedright\textit{$N=1500$. The same out-of-fold indices are redrawn inside each of the 12 regimes and reused across all 16 coalitions.}\par}
\vspace{0.12em}
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l c c c c@{}}
\toprule
& \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{\mbox{$-\mathrm{LogLoss}_{\mathrm{OOF}}$}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Family pair & RF & LR & RF & LR \\
\midrule
"""
    body += _sii_block(frame, "N1500_SNR20")
    body += r"""
\bottomrule
\end{tabular*}
\vspace{0.35em}
{\raggedright\textit{$N=500$}\par}
\vspace{0.12em}
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l c c c c@{}}
\toprule
& \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{\mbox{$-\mathrm{LogLoss}_{\mathrm{OOF}}$}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Family pair & RF & LR & RF & LR \\
\midrule
"""
    body += _sii_block(frame, "N500_SNR20")
    body += r"""
\bottomrule
\end{tabular*}
}
\par\smallskip
{\raggedright\footnotesize The point is the pairwise interaction of the pooled out-of-fold characteristic. All 48 intervals lie strictly below zero and are narrower than the independent parametric intervals earlier in Panel~B. Macro-F1 points differ from those parametric estimates by less than $0.0053$ because this point pools the out-of-fold predictions and the published point averages the five folds. $-\mathrm{LogLoss}_{\mathrm{OOF}}$ points match the published estimates to $10^{-10}$.\par}
\end{table}
"""
    path.write_text(body.lstrip(), encoding="utf-8")
    logger.info("Wrote %s", path)


def write_state27(path: Path) -> None:
    frame = pd.read_csv(_CONTROLS / "broja_27state" / "tables" / "broja_27state_wide.csv")
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            " & ".join(
                [
                    str(row["family"]).capitalize(),
                    _round(float(row["U_i"]), 3),
                    _round(float(row["U_i_null_mean"]), 4),
                    _round(float(row["U_i_q95"]), 3),
                    _round(float(row["U_i_p_right"]), 3),
                    _round(float(row["U_i_p_holm"]), 3),
                    _round(float(row["U_rest"]), 3),
                    _round(float(row["R"]), 3),
                    _round(float(row["S"]), 3),
                    _round(float(row["I"]), 3),
                ]
            )
            + r" \\"
        )
    body = r"""
\begin{table}[pos=htbp]
\centering
\parbox{\tblwidth}{\rightskip=0pt\sffamily\small\textbf{\color{scolor}Table~S10 (continued)}\par\vskip2pt}
\vspace{0.35em}
{\scriptsize
{\raggedright\textit{Panel D: Uncompressed 27-state rest. $X_{-i}$ is the product of the other three family 3-bin codes ($B=100$, product seed $7000$). Bits.}\par}
\vspace{0.25em}
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r r r r r@{}}
\toprule
Family & $U_i$ & null & q95 & $p_{\mathrm{right}}$ & $p_{\mathrm{H}}$ & $U_{\mathrm{rest}}$ & $R$ & $S$ & $I$ \\
\midrule
"""
    body += "\n".join(rows)
    body += r"""
\bottomrule
\end{tabular*}
}
\par\smallskip
{\raggedright\footnotesize Observed $U_i$ matches the archived 27-state record to $10^{-6}$. $I=2.530$ bits is the same joint atom on every row. Column $p_{\mathrm{H}}$ denotes the Holm-adjusted probability $p_{\mathrm{holm}}$; Holm uses $m=4$ families inside each atom. Transition $U_i$ does not clear $0.05$. Synergy lies below its null on every family ($p_{\mathrm{holm}}=1.000$). This panel does not replace the PC1 one-versus-rest band $0.526$--$0.596$ bits in Panel~A.\par}
\end{table}
"""
    path.write_text(body.lstrip(), encoding="utf-8")
    logger.info("Wrote %s", path)


def write_tau(path: Path) -> None:
    kl = pd.read_csv(_CONTROLS / "tau_subsample" / "tables" / "dhvg_kl_summary.csv")
    auroc = pd.read_csv(_CONTROLS / "tau_subsample" / "tables" / "original_vs_iaaft_auroc.csv")
    rf = auroc.loc[
        (auroc["model"] == "random_forest") & (auroc["view"].isin(["OPN", "Transition"]))
    ]
    lines = []
    for _, row in kl.sort_values(["system", "snr", "tau"], ascending=[True, False, True]).iterrows():
        snr = r"$\infty$" if str(row["snr"]) in {"inf", "Infinity"} or float(row["snr"]) > 100 else "20"
        block = rf.loc[
            (rf["system"] == row["system"])
            & (rf["tau"] == row["tau"])
            & (rf["snr"].astype(str) == str(row["snr"]))
        ]
        scores = {
            str(item["view"]): _round(float(item["auroc_mean"]), 3) for _, item in block.iterrows()
        }
        opn = scores.get("OPN", "---")
        trans = scores.get("Transition", "---")
        system = "Lorenz" if row["system"] == "lorenz" else r"R\"ossler"
        lines.append(
            f"{system} & {int(row['tau'])} & {snr} & "
            f"{_round(float(row['kl_median_original']), 4)} & "
            f"{_round(float(row['kl_median_iaaft']), 4)} & "
            f"{_round(float(row['auroc']), 3)} & {_p(float(row['wilcoxon_p']))} & "
            f"{opn} & {trans} \\\\"
        )
    body = r"""
\begin{table}[pos=htbp]
\centering
\caption{Sampling stride on Lorenz ($\Delta t=0.02$) and R\"ossler ($\Delta t=0.05$) at effective length $N=1500$ ($R=20$). The retained series is a stride-$\tau$ sample of a longer RK4 record. $\tau_{\mathrm{AMI}}$ is the first minimum of the average mutual information on the clean fine series: $9$ on Lorenz and $25$ on R\"ossler. $D_{\mathrm{KL}}^{(\mathrm{dHVG})}$ medians compare the original with its IAAFT surrogate; the AUROC in that block uses $D_{\mathrm{KL}}$ as a scalar score. OPN and Transition are Random Forest original-versus-IAAFT AUROCs after a variance screen fit inside that binary panel.}
\label{tab:S11}
\vspace{0.3em}
{\scriptsize
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r c r r r r r r@{}}
\toprule
& & & \multicolumn{4}{c}{$D_{\mathrm{KL}}^{(\mathrm{dHVG})}$} & \multicolumn{2}{c}{RF AUROC} \\
\cmidrule(lr){4-7}\cmidrule(lr){8-9}
System & $\tau$ & SNR & orig. & IAAFT & AUROC & $p$ & OPN & Transition \\
\midrule
"""
    body += "\n".join(lines)
    body += r"""
\bottomrule
\end{tabular*}
}
\par\smallskip
{\raggedright\footnotesize The $\tau=1$, $20\,\mathrm{dB}$ divergence reproduces Table~6, Panel~B. The supervised Transition AUROC at that cell is $0.825$ here and $0.688$ in Table~6, Panel~B, because this screen is fit on the binary Lorenz panel rather than on the seven-regime surrogate matrix. From $\tau\ge 5$ both Lorenz views reach $1.000$ at $20\,\mathrm{dB}$.\par}
\end{table}
"""
    path.write_text(body.lstrip(), encoding="utf-8")
    logger.info("Wrote %s", path)


def write_decimation(path: Path) -> None:
    comparison = pd.read_csv(
        _CONTROLS / "pure_decimation" / "tables" / "pure_decimation_vs_interp.csv"
    )
    blocks = pd.read_csv(
        _CONTROLS / "pure_decimation" / "tables" / "transition_weight_blocks.csv"
    )
    lines = []
    for _, row in comparison.iterrows():
        lines.append(
            f"{row['method']} & {_round(float(row['drift_pure']), 3)} & "
            f"{_signed(float(row['delta_f1_rf_pure']), 3)} & "
            f"{_signed(float(row['delta_f1_lr_pure']), 3)} & "
            f"{_signed(float(row['delta_f1_rf_interp']), 3)} & "
            f"{_signed(float(row['delta_f1_lr_interp']), 3)} \\\\"
        )
    weight_labels = {"raw": "Raw", "sum_normalized": "Sum-normalized"}
    block_labels = {"spectral": "Spectral", "topo_directional": "Topo./dir."}
    model_labels = {"logistic": "LR", "random_forest": "RF"}
    aux = []
    keep = blocks.loc[blocks["block"].isin(["spectral", "topo_directional"])]
    for _, row in keep.iterrows():
        aux.append(
            f"{row['method']} & {weight_labels[str(row['weight_mode'])]} & "
            f"{block_labels[str(row['block'])]} & {model_labels[str(row['model'])]} & "
            f"{_round(float(row['drift']), 3)} & {_signed(float(row['delta_f1']), 3)} \\\\"
        )
    body = r"""
\begin{table}[pos=htbp]
\centering
\caption{Pure decimation to length $N/2=750$ against the published decimation-plus-linear-interpolation column (Table~S6). Both arms train on clean series of length $N=1500$ and score the perturbed series out of distribution. Panel~B isolates spectral and topological/directional blocks of STN and OPN, with and without dividing every transition weight by the total weight sum.}
\label{tab:S12}
\vspace{0.3em}
{\scriptsize
{\raggedright\textit{Panel A: Median drift and $\Delta\mathrm{Macro\text{-}F1}$}\par}
\vspace{0.2em}
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r r@{}}
\toprule
Method & Drift, pure & RF pure & LR pure & RF interp. & LR interp. \\
\midrule
"""
    body += "\n".join(lines)
    body += r"""
\bottomrule
\end{tabular*}
\vspace{0.45em}
{\raggedright\textit{Panel B: STN and OPN blocks}\par}
\vspace{0.2em}
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l l l l r r@{}}
\toprule
Method & Weights & Block & Model & Drift & $\Delta$F1 \\
\midrule
"""
    body += "\n".join(aux)
    body += r"""
\bottomrule
\end{tabular*}
}
\par\smallskip
{\raggedright\footnotesize The interpolated column is read from the published invariance table and is not recomputed. Sum-normalization changes spectral drift and leaves the topological/directional block unchanged. Dividing $W$ by the total weight sum halves the spectral LR loss (OPN $-0.465\to-0.224$; STN $-0.448\to-0.251$), moves the STN RF spectral loss from $-0.404$ to $-0.499$, and leaves the RF spectral loss of OPN at $-0.519$.\par}
\end{table}
"""
    path.write_text(body.lstrip(), encoding="utf-8")
    logger.info("Wrote %s", path)


def write_timing(path: Path) -> None:
    frame = pd.read_csv(_CONTROLS / "timing_split" / "tables" / "timing_split_summary.csv")
    level_labels = {"method": "Method", "family": "Family"}
    name_labels = {
        "visibility": "Visibility",
        "proximity": "Proximity",
        "transition": "Transition",
        "similarity": "Similarity",
    }
    lines = []
    for _, row in frame.iterrows():
        published = r"{-}{-}" if pd.isna(row["published_ms_mean"]) else _round(float(row["published_ms_mean"]), 1)
        deviation = r"{-}{-}" if pd.isna(row["deviation_percent"]) else _round(float(row["deviation_percent"]), 1)
        name = name_labels.get(str(row["name"]), str(row["name"]))
        lines.append(
            f"{level_labels[str(row['level'])]} & {name} & "
            f"{_round(float(row['total_ms_mean']), 1)} & "
            f"{_round(float(row['build_percent']), 1)} & "
            f"{_round(float(row['descriptor_percent']), 1)} & "
            f"{published} & {deviation} \\\\"
        )
    body = r"""
\begin{table}[pos=htbp]
\centering
\caption{Idle-CPU split of graph construction and extraction of the 16 descriptors at $N=1500$ (one realization per regime, seed of realization 0; mean across the 12 regimes). Visibility excludes dHVG, as in Table~5. Published totals are the Table~5 family means. Deviations stay inside $[-3.3\%,\,+3.8\%]$.}
\label{tab:S13}
\vspace{0.3em}
{\scriptsize
\noindent\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l l r r r r r@{}}
\toprule
Level & Name & Total (ms) & Build (\%) & Descriptors (\%) & Table~5 (ms) & Deviation (\%) \\
\midrule
"""
    body += "\n".join(lines)
    body += r"""
\bottomrule
\end{tabular*}
}
\par\smallskip
{\raggedright\footnotesize Table~5 keeps the published totals. On Visibility and Proximity, descriptor extraction accounts for $98.5\%$ and $93.0\%$ of the measured total.\par}
\end{table}
"""
    path.write_text(body.lstrip(), encoding="utf-8")
    logger.info("Wrote %s", path)


def main() -> None:
    """Export the five supplementary fragments."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _OUT.mkdir(parents=True, exist_ok=True)
    write_paired_sii(_OUT / "table_s5_paired.tex")
    write_state27(_OUT / "table_s10_state27.tex")
    write_tau(_OUT / "table_s11_tau.tex")
    write_decimation(_OUT / "table_s12_decimation.tex")
    write_timing(_OUT / "table_s13_timing.tex")


if __name__ == "__main__":
    main()
