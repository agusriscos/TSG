"""Supplementary Figure S10 for the RQ5 causal controls.

Panel (a) shows the matched Topo-4 minus Spectral-4 gap for the connected
and thresholded groups, together with the unmatched kNN gap. Panel (b)
compares Topo-2 with Spectral-2 inside Visibility and Transition. Panel (c)
compares the analytical correlation bound with the empirical percentile and
the mean edge density. Scores are read from the causal-control tables. This
module does not refit classifiers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from tsg.audit.manuscript_figure8 import snr_label

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_SNR = ("inf", "20", "10", "0")
_GROUP_COLOR = {"A": "#1f6a62", "B": "#a34536", "kNN": "#5c4d8a"}
_FAMILY_COLOR = {"A1_visibility": "#4c78a8", "A2_transition": "#f28e2b"}
_P95_COLOR = {500: "#8eafd2", 1000: "#3d6f9c", 1500: "#1c3d6e"}
_DENSITY_COLOR = {500: "#9db8b0", 1000: "#4f7d74", 1500: "#1f4a44"}
_DENSITY_INK = "#1f4a44"
_THRESHOLD_RED = "#a34536"
_RF = "random_forest"
_LR = "logistic"


@dataclass(frozen=True)
class GapPoint:
    """One SNR gap on panel (a).

    Attributes
    ----------
    snr
        Display token ``inf``, ``20``, ``10``, or ``0``.
    group
        ``A``, ``B``, or ``kNN``.
    model
        ``random_forest`` or ``logistic``.
    gap
        Topological minus spectral Macro-F1.
    """

    snr: str
    group: str
    model: str
    gap: float


@dataclass(frozen=True)
class FamilyPoint:
    """One Visibility or Transition score on panel (b)."""

    snr: str
    group: str
    model: str
    topo2: float
    spectral2: float
    topo2_q25: float = float("nan")
    topo2_q75: float = float("nan")
    pct_above: float = float("nan")


@dataclass(frozen=True)
class CorrelationPoint:
    """One Correlation-bound cell on panel (c)."""

    n: int
    snr: str
    rho_max: float
    p95: float
    density: float


def _snr_key(value: object) -> str:
    """Normalize a stored SNR token to the figure axis order."""
    text = str(value).strip()
    if text.lower() in {"inf", "infinity", "+inf"}:
        return "inf"
    return str(int(float(text)))


def _apply_style() -> None:
    """Match the Elsevier sans-serif geometry of Figure 8."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [_FONT]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["text.color"] = _INK
    plt.rcParams["axes.labelcolor"] = _INK


def load_gap_points(tables_dir: Path | str) -> tuple[GapPoint, ...]:
    """Read Group A/B matched gaps and the unmatched kNN gap at ``N=1500``."""
    root = Path(tables_dir)
    summary = pd.read_csv(root / "control2_summary.csv")
    points: list[GapPoint] = []
    for record in summary.to_dict(orient="records"):
        if int(record["N"]) != 1500 or str(record["group"]) not in {"A", "B"}:
            continue
        points.append(
            GapPoint(
                snr=_snr_key(record["SNR"]),
                group=str(record["group"]),
                model=str(record["model"]),
                gap=float(record["gap_median"]),
            )
        )
    stratified = pd.read_csv(root / "control1_stratified.csv")
    knn = stratified.loc[
        (stratified["N"] == 1500)
        & (stratified["group"] == "kNN")
        & (stratified["model"] == _RF)
    ]
    by_view = {
        (_snr_key(row["SNR"]), str(row["view"])): float(row["macro_f1_mean"])
        for row in knn.to_dict(orient="records")
    }
    for snr in _SNR:
        points.append(
            GapPoint(
                snr=snr,
                group="kNN",
                model=_RF,
                gap=by_view[(snr, "topological_only")] - by_view[(snr, "spectral_only")],
            )
        )
    return tuple(points)


def load_family_points(tables_dir: Path | str) -> tuple[FamilyPoint, ...]:
    """Read Visibility and Transition Topo-2 and Spectral-2 scores at ``N=1500``.

    Quartiles and the share of pairs above Spectral-2 come from the family
    Topo-2 summary when that table is present. Panel (b) uses them for the
    RF interquartile band and the dominance notes.
    """
    root = Path(tables_dir)
    frame = pd.read_csv(root / "groupA_diag_family_gaps.csv")
    summary_path = root / "groupA_diag_family_topo2_summary.csv"
    quartiles: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    if summary_path.is_file():
        summary = pd.read_csv(summary_path)
        for record in summary.to_dict(orient="records"):
            quartiles[(_snr_key(record["SNR"]), str(record["group"]), str(record["model"]))] = (
                float(record["topo2_q25"]),
                float(record["topo2_q75"]),
                float(record["pct_pairs_gt_spectral2"]),
            )
    points: list[FamilyPoint] = []
    for record in frame.to_dict(orient="records"):
        if int(record["N"]) != 1500:
            continue
        if str(record["group"]) not in _FAMILY_COLOR:
            continue
        key = (_snr_key(record["SNR"]), str(record["group"]), str(record["model"]))
        q25, q75, pct = quartiles.get(
            key,
            (float("nan"), float("nan"), float(record["pct_topo2_gt_spectral2"])),
        )
        points.append(
            FamilyPoint(
                snr=key[0],
                group=key[1],
                model=key[2],
                topo2=float(record["topo2_median"]),
                spectral2=float(record["spectral2"]),
                topo2_q25=q25,
                topo2_q75=q75,
                pct_above=pct,
            )
        )
    return tuple(points)


def load_correlation_points(tables_dir: Path | str) -> tuple[CorrelationPoint, ...]:
    """Read the analytical bound and the empirical Correlation summaries."""
    frame = pd.read_csv(Path(tables_dir) / "control3_correlation_bound.csv")
    return tuple(
        CorrelationPoint(
            n=int(record["N"]),
            snr=_snr_key(record["SNR"]),
            rho_max=float(record["rho_max"]),
            p95=float(record["empirical_p95"]),
            density=float(record["mean_edge_density"]),
        )
        for record in frame.to_dict(orient="records")
    )


def _series(points: tuple[GapPoint, ...], group: str, model: str) -> np.ndarray:
    """Return gaps in display SNR order, or raise if a cell is missing."""
    lookup = {(point.snr, point.group, point.model): point.gap for point in points}
    return np.array([lookup[(snr, group, model)] for snr in _SNR], dtype=float)


def _family_series(
    points: tuple[FamilyPoint, ...],
    group: str,
    model: str,
    field: str,
) -> np.ndarray:
    """Return one family score in display SNR order."""
    lookup = {(point.snr, point.group, point.model): point for point in points}
    return np.array([getattr(lookup[(snr, group, model)], field) for snr in _SNR], dtype=float)


def _despine(ax: plt.Axes) -> None:
    """Keep the left and bottom spines in the manuscript ink."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_INK)
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(colors=_INK, labelsize=7.2, length=2.4, width=0.45)


def _letter(ax: plt.Axes, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    """Place a bold panel letter above the axes."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        color=_INK,
        ha="left",
        va="bottom",
        clip_on=False,
    )


def build_figure_s10(
    gaps: tuple[GapPoint, ...],
    families: tuple[FamilyPoint, ...],
    correlations: tuple[CorrelationPoint, ...],
) -> plt.Figure:
    """Draw the three RQ5 control panels.

    Parameters
    ----------
    gaps
        Matched Group A and Group B gaps, plus the unmatched kNN gap.
    families
        Topo-2 and Spectral-2 scores for Visibility and Transition.
    correlations
        Analytical bound, empirical 95th percentile, and mean edge density.
    """
    _apply_style()
    fig = plt.figure(figsize=(6.48, 6.35))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.02, 1.05, 1.12], hspace=0.90, wspace=0.32)
    x = np.arange(len(_SNR), dtype=float)
    _paint_gaps(fig.add_subplot(grid[0, :]), gaps, x)
    _paint_family(fig.add_subplot(grid[1, 0]), families, "A1_visibility", "Visibility", x, letter="(b)")
    _paint_family(fig.add_subplot(grid[1, 1]), families, "A2_transition", "Transition", x, letter="")
    _paint_correlation(fig.add_subplot(grid[2, :]), correlations, x)
    return fig


def _paint_gaps(ax: plt.Axes, gaps: tuple[GapPoint, ...], x: np.ndarray) -> None:
    """Draw opposite gap trajectories at ``N=1500``."""
    ax.set_gid("s10-gaps")
    ax.axhline(0.0, color="#8d8478", linewidth=0.7, linestyle=(0, (2.2, 1.5)), zorder=1)
    specs = (
        ("A", _RF, "-", "o", "Group A, Topo-4 $-$ Spectral-4, RF"),
        ("A", _LR, (0, (2.2, 1.2)), "s", "Group A, Topo-4 $-$ Spectral-4, LR"),
        ("B", _RF, "-", "o", "Group B, Topo-4 $-$ Spectral-4, RF"),
        ("B", _LR, (0, (2.2, 1.2)), "s", "Group B, Topo-4 $-$ Spectral-4, LR"),
        ("kNN", _RF, "-", "D", "kNN, Topo-only $-$ Spectral-4, RF"),
    )
    for group, model, linestyle, marker, label in specs:
        line = ax.plot(
            x,
            _series(gaps, group, model),
            color=_GROUP_COLOR[group],
            linestyle=linestyle,
            marker=marker,
            markersize=3.6,
            linewidth=1.15,
            label=label,
            zorder=3,
        )[0]
        line.set_gid(f"gap-{group}-{model}")
    _finish_snr_axis(ax, x, r"$\Delta$ Macro-F1")
    ax.set_ylim(-0.18, 0.34)
    _letter(ax, "(a)")
    ax.legend(
        frameon=False,
        fontsize=6.0,
        loc="lower left",
        bbox_to_anchor=(0.08, 1.01),
        ncol=2,
        borderaxespad=0.0,
        handlelength=2.0,
        columnspacing=0.8,
        labelspacing=0.18,
    )
    for text in ax.get_legend().get_texts():
        text.set_color(_INK)


def _paint_family(
    ax: plt.Axes,
    families: tuple[FamilyPoint, ...],
    group: str,
    title: str,
    x: np.ndarray,
    *,
    letter: str,
) -> None:
    """Draw Topo-2 and Spectral-2 for one Group-A family."""
    ax.set_gid(f"s10-{group}")
    ax.axhline(0.125, color="#8d8478", linewidth=0.6, linestyle=(0, (1.2, 1.2)), zorder=1)
    color = _FAMILY_COLOR[group]
    q25 = _family_series(families, group, _RF, "topo2_q25")
    q75 = _family_series(families, group, _RF, "topo2_q75")
    if np.isfinite(q25).all() and np.isfinite(q75).all():
        band = ax.fill_between(x, q25, q75, color=color, alpha=0.16, linewidth=0, zorder=2)
        band.set_gid(f"family-{group}-iqr")
    for model, linestyle, marker in ((_RF, "-", "o"), (_LR, (0, (2.2, 1.2)), "s")):
        topo = ax.plot(
            x,
            _family_series(families, group, model, "topo2"),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=3.4,
            linewidth=1.15,
            zorder=3,
        )[0]
        topo.set_gid(f"family-{group}-{model}-topo2")
        spec = ax.plot(
            x,
            _family_series(families, group, model, "spectral2"),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=3.2,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=0.8,
            linewidth=1.05,
            zorder=2,
        )[0]
        spec.set_gid(f"family-{group}-{model}-spectral2")
    _finish_snr_axis(ax, x, "Macro-F1" if letter else "")
    ax.set_ylim(0.0, 1.05)
    ax.text(0.98, 0.90, title, transform=ax.transAxes, ha="right", va="top", fontsize=8.0, color=_INK)
    chance = ax.text(
        0.04,
        0.162,
        "chance = 0.125",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="#8d8478",
        zorder=4,
    )
    chance.set_gid(f"chance-{group}")
    note = _dominance_note(families, group)
    if note:
        if group == "A2_transition":
            placed = ax.text(
                3.12,
                0.80,
                note,
                ha="right",
                va="top",
                fontsize=5.8,
                color=_INK,
                zorder=4,
            )
        else:
            placed = ax.text(
                0.06,
                0.34,
                note,
                ha="left",
                va="center",
                fontsize=5.8,
                color=_INK,
                zorder=4,
            )
        placed.set_gid(f"dominance-{group}")
    if letter:
        _letter(ax, letter, x=-0.14, y=1.24)
        legend = ax.legend(
            handles=[
                Line2D([0], [0], color=_INK, marker="o", linestyle="-", markersize=3.6, label="Topo-2, RF"),
                Line2D(
                    [0],
                    [0],
                    color=_INK,
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor=_INK,
                    linestyle="-",
                    markersize=3.4,
                    label="Spectral-2, RF",
                ),
                Line2D(
                    [0],
                    [0],
                    color=_INK,
                    marker="s",
                    linestyle=(0, (2.2, 1.2)),
                    markersize=3.4,
                    label="Topo-2, LR",
                ),
                Line2D(
                    [0],
                    [0],
                    color=_INK,
                    marker="s",
                    markerfacecolor="white",
                    markeredgecolor=_INK,
                    linestyle=(0, (2.2, 1.2)),
                    markersize=3.2,
                    label="Spectral-2, LR",
                ),
            ],
            frameon=False,
            fontsize=6.0,
            loc="lower left",
            bbox_to_anchor=(0.02, 1.02),
            ncol=2,
            borderaxespad=0.0,
            handlelength=1.8,
            columnspacing=0.8,
            labelspacing=0.22,
        )
        for text in legend.get_texts():
            text.set_color(_INK)


def _dominance_note(families: tuple[FamilyPoint, ...], group: str) -> str:
    """Return the Table S8 Panel B dominance line for one family, or empty."""
    rf = [point for point in families if point.group == group and point.model == _RF]
    if len(rf) != len(_SNR) or not all(np.isfinite(point.pct_above) for point in rf):
        return ""
    if group == "A1_visibility":
        zero = next(point for point in rf if point.snr == "0")
        if abs(zero.pct_above - 100.0) < 1e-6:
            return "100% > Spec-2 (0 dB)"
        return ""
    if group == "A2_transition" and all(abs(point.pct_above) < 1e-6 for point in rf):
        return "0% > Spec-2 (RF, all SNR)"
    return ""


def _paint_correlation(
    ax: plt.Axes,
    correlations: tuple[CorrelationPoint, ...],
    x: np.ndarray,
) -> None:
    """Draw the analytical bound against the empirical Correlation summaries."""
    ax.set_gid("s10-correlation")
    lookup = {(point.n, point.snr): point for point in correlations}
    rho = [lookup[(1500, snr)].rho_max for snr in _SNR]
    rho_line = ax.plot(x, rho, color=_INK, marker="o", markersize=3.6, linewidth=1.25, label=r"$\rho_{\max}$", zorder=3)[0]
    rho_line.set_gid("rho-max")
    threshold = ax.axhline(
        0.75,
        color=_THRESHOLD_RED,
        linewidth=0.7,
        linestyle=(0, (2.2, 1.4)),
        label=r"$\theta_c=0.75$",
        zorder=1,
    )
    threshold.set_gid("theta-c")
    for n, marker in ((500, "v"), (1000, "s"), (1500, "D")):
        p95 = [lookup[(n, snr)].p95 for snr in _SNR]
        line = ax.plot(
            x,
            p95,
            color=_P95_COLOR[n],
            marker=marker,
            markersize=3.4,
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=1.0,
            label=f"p95, N={n}",
            zorder=2,
        )[0]
        line.set_gid(f"p95-{n}")
    density_axis = ax.twinx()
    density_axis.set_gid("s10-density")
    for n, linestyle in ((500, (0, (1.4, 1.1))), (1000, (0, (2.4, 1.2))), (1500, (0, (3.2, 1.2)))):
        density = [lookup[(n, snr)].density for snr in _SNR]
        line = density_axis.plot(
            x,
            density,
            color=_DENSITY_COLOR[n],
            linestyle=linestyle,
            linewidth=1.05,
            label=f"density, N={n}",
            zorder=2,
        )[0]
        line.set_gid(f"density-{n}")
    _finish_snr_axis(ax, x, "Correlation")
    ax.set_ylim(0.0, 1.08)
    density_axis.set_ylim(0.0, 0.55)
    density_axis.set_ylabel("Mean edge density", fontsize=8.0, color=_DENSITY_INK, labelpad=2)
    density_axis.tick_params(colors=_DENSITY_INK, labelsize=7.2, length=2.4, width=0.45)
    density_axis.spines["top"].set_visible(False)
    density_axis.spines["left"].set_visible(False)
    density_axis.spines["right"].set_color(_DENSITY_INK)
    density_axis.spines["bottom"].set_visible(False)
    overlap = ax.text(
        2.40,
        1.015,
        r"$N \in \{500, 1000, 1500\}$ curves overlap",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=_INK,
        zorder=4,
    )
    overlap.set_gid("s10-overlap-note")
    rho_note = ax.text(
        3.18,
        0.80,
        r"$\rho_{\max} = 0.50 < \theta_c$" + "\ndensity = 0.001",
        ha="right",
        va="bottom",
        fontsize=6.0,
        color=_INK,
        linespacing=1.15,
        zorder=4,
    )
    rho_note.set_gid("s10-rho-note")
    _letter(ax, "(c)")
    left_handles, left_labels = ax.get_legend_handles_labels()
    right_handles, right_labels = density_axis.get_legend_handles_labels()
    left_legend = ax.legend(
        left_handles,
        left_labels,
        frameon=False,
        fontsize=5.8,
        title="Correlation (left)",
        title_fontsize=6.0,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
        borderaxespad=0.0,
        handlelength=1.7,
        columnspacing=0.7,
        labelspacing=0.16,
    )
    left_legend.get_title().set_color(_INK)
    ax.add_artist(left_legend)
    right_legend = ax.legend(
        right_handles,
        right_labels,
        frameon=False,
        fontsize=5.8,
        title="Mean edge density (right)",
        title_fontsize=6.0,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=1,
        borderaxespad=0.0,
        handlelength=1.8,
        labelspacing=0.16,
    )
    right_legend.get_title().set_color(_DENSITY_INK)
    for text in left_legend.get_texts():
        text.set_color(_INK)
    for text in right_legend.get_texts():
        text.set_color(_DENSITY_INK)


def _finish_snr_axis(ax: plt.Axes, x: np.ndarray, ylabel: str) -> None:
    """Apply the shared SNR ticks and manuscript spines."""
    ax.set_xlim(-0.25, 3.25)
    ax.set_xticks(list(x))
    ax.set_xticklabels([snr_label(snr) for snr in _SNR])
    ax.set_xlabel("SNR (dB)", fontsize=8.0, color=_INK, labelpad=1)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.0, color=_INK, labelpad=2)
    ax.yaxis.grid(True, linestyle=":", color="#e3e3e3", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    _despine(ax)


def save_figure_s10(tables_dir: Path | str, dest: Path | str) -> Path:
    """Write Figure S10 from the causal-control tables."""
    source = Path(tables_dir)
    figure = build_figure_s10(
        load_gap_points(source),
        load_family_points(source),
        load_correlation_points(source),
    )
    destination = Path(dest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    logger.info("Wrote %s", destination)
    return destination
