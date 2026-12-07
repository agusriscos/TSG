"""Manuscript Figure 5: Pareto frontier, exact Shapley values, and SII.

Panels follow Section 4.2 and Table 5. The 15 non-empty family subsets,
exact Shapley values with ``B=1000`` bootstrap intervals, and pairwise
Shapley interaction indices are read from the cached N=1500 / SNR=20 dB
tables. This module does not refit classifiers or redraw the bootstrap.

Family names come from :mod:`tsg.audit.publication_labels`. Family colors
on panel (b) are the Fig. S7 palette in
:data:`tsg.audit.plotting.FAMILY_COLORS`.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator

from tsg.audit.information import FAMILY_SHORT
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    FAMILY_PUBLICATION_ORDER,
    family_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_MUTED = "#6a6a6a"
_OFF_FRONT = "#c4c4c4"
_FONT = "DejaVu Sans"
_RF = "random_forest"
_LR = "logistic"
_MODELS = (_RF, _LR)
_FAMILY_FROM_SHORT = {short: family for family, short in FAMILY_SHORT.items()}

# Subsets named in Section 4.2 and in the Figure 5 caption brief.
_LABELED_KEYS = ("trans", "sim", "trans+sim", "vis+sim", "prox", "vis+prox", "full")

# Data coordinates on the log-time axis. Tuned so the six callouts sit in
# open regions and their leader lines do not cross another callout.
_CALLOUT_LAYOUT: dict[str, tuple[float, float, str, str, str]] = {
    # key: x, y, ha, va, arrow target ("rf", "lr", or "mid")
    # Left cluster: Transition above its marker, Similarity above its own
    # marker, Transition + Similarity below the front so the leaders do not cross.
    "trans": (11.2, 0.990, "center", "bottom", "rf"),
    "sim": (37.5, 0.948, "center", "bottom", "lr"),
    "trans+sim": (88.0, 0.745, "left", "center", "rf"),
    "vis+sim": (430.0, 1.030, "center", "bottom", "rf"),
    "prox": (2300.0, 0.700, "center", "top", "mid"),
    # Visibility + Proximity (RF optimum) sits above the marker; Full
    # (LR optimum) sits below and to the right. The two series share
    # almost the same runtime, so the labels cannot share a callout.
    "vis+prox": (8200.0, 1.048, "center", "bottom", "rf"),
    "full": (14500.0, 0.760, "right", "center", "lr"),
}


@dataclass(frozen=True)
class Figure5Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the class text width
        (192 mm paper, 13.7 mm margins → 164.6 mm).
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Raster fallback. The figure itself is vector.
    """

    width_in: float = 6.48
    height_in: float = 6.28
    pad_inches: float = 0.06
    dpi: int = 300


@dataclass(frozen=True)
class SubsetPoint:
    """One model evaluated on one non-empty family subset."""

    key: str
    families: tuple[str, ...]
    model: str
    macro_f1_mean: float
    macro_f1_std: float
    time_ms_mean: float
    time_ms_std: float
    on_pareto_front: bool

    @property
    def display_name(self) -> str:
        """Table 2 names joined in publication order, or ``Full``."""
        return subset_display_name(self.families)


@dataclass(frozen=True)
class PhiEstimate:
    """Exact Shapley value and its bootstrap interval for one family."""

    model: str
    family: str
    phi: float
    ci_low: float
    ci_high: float
    n_bootstrap: int


@dataclass(frozen=True)
class SiiEstimate:
    """Pairwise Shapley interaction index."""

    model: str
    pair: str
    families: tuple[str, str]
    sii: float

    @property
    def display_name(self) -> str:
        """Two-line Table 2 label, top-to-bottom as in Table 5."""
        left, right = self.families
        return f"{family_label(left)}\n+ {family_label(right)}"


@dataclass(frozen=True)
class CoalitionBaseline:
    """Empty-coalition and grand-coalition values for one model."""

    model: str
    v_empty: float
    v_full: float


@dataclass(frozen=True)
class ParetoCallout:
    """Leader-line label for one key subset on panel (a)."""

    key: str
    text: str
    dominated: bool


@dataclass(frozen=True)
class Figure5Data:
    """Cached RQ2 tables behind Figure 5."""

    subsets: tuple[SubsetPoint, ...]
    phi: tuple[PhiEstimate, ...]
    sii: tuple[SiiEstimate, ...]
    baselines: tuple[CoalitionBaseline, ...]


def default_tables_dir() -> Path:
    """Return the N=1500 / SNR=20 dB paper-bundle table directory."""
    return (
        Path(__file__).resolve().parents[3]
        / "outputs"
        / "n1500_snr20_bundle"
        / "paper_bundle"
        / "tables"
    )


def round_half_up(value: float, digits: int) -> float:
    """Round half away from zero to ``digits`` decimal places.

    Parameters
    ----------
    value
        Finite measurement.
    digits
        Decimal places retained.

    Returns
    -------
    float
        Rounded value. Panel B and the SII columns of Table 5 use this
        rule directly. Panel A φ intervals are printed from
        :func:`round_table5_phi`.
    """
    quantum = Decimal("1").scaleb(-int(digits))
    decimal = Decimal(format(float(value), ".12f")).quantize(
        quantum,
        rounding=ROUND_HALF_UP,
    )
    return float(decimal)


def round_table5_phi(value: float) -> float:
    """Print a Panel A φ or CI endpoint the way Table 5 does.

    The manuscript rounds half-up to four decimal places and then to
    three. That second step is what prints the visibility RF lower
    endpoint ``0.22950`` as ``0.230`` and the transition RF upper
    endpoint ``0.24448`` as ``0.245``.
    """
    return round_half_up(round_half_up(value, 4), 3)


def subset_display_name(families: tuple[str, ...]) -> str:
    """Return the publication name of a family coalition.

    Parameters
    ----------
    families
        Family ids stored in the Pareto table.

    Returns
    -------
    str
        ``Full`` for the grand coalition, otherwise Table 2 names in
        :data:`~tsg.audit.publication_labels.FAMILY_PUBLICATION_ORDER`
        joined with `` + ``.
    """
    present = set(families)
    ordered = tuple(family for family in FAMILY_PUBLICATION_ORDER if family in present)
    if len(ordered) != len(present):
        unknown = sorted(present.difference(FAMILY_PUBLICATION_ORDER))
        raise ValueError(f"Unknown TS2G families in subset: {unknown}")
    if len(ordered) == len(FAMILY_PUBLICATION_ORDER):
        return "Full"
    return " + ".join(family_label(family) for family in ordered)


def runtime_label(time_ms: float) -> str:
    """Format a per-series runtime as in Section 4.2.

    Times of at least one second are printed in seconds to two decimal
    places (``1.61 s``, ``3.62 s``, ``5.24 s``). Shorter times stay in
    milliseconds with one decimal place.
    """
    if float(time_ms) >= 1000.0:
        seconds = round_half_up(float(time_ms) / 1000.0, 2)
        return f"{seconds:.2f} s"
    milliseconds = round_half_up(float(time_ms), 1)
    return f"{milliseconds:.1f} ms"


def pareto_callouts(subsets: tuple[SubsetPoint, ...]) -> tuple[ParetoCallout, ...]:
    """Build the six panel-(a) labels from the cached subset rows.

    Proximity is marked dominated only when it lies off both fronts.
    """
    callouts: list[ParetoCallout] = []
    for key in _LABELED_KEYS:
        rows = tuple(row for row in subsets if row.key == key)
        if len(rows) != 2:
            raise ValueError(f"Expected RF and LR rows for subset {key!r}.")
        dominated = not any(row.on_pareto_front for row in rows)
        name = rows[0].display_name
        clock = runtime_label(rows[0].time_ms_mean)
        if key == "vis+prox":
            rf = next(row for row in rows if row.model == _RF)
            score = round_half_up(rf.macro_f1_mean, 3)
            text = f"Visibility + Proximity\n{runtime_label(rf.time_ms_mean)}, RF {score:.3f}"
        elif key == "full":
            lr = next(row for row in rows if row.model == _LR)
            score = round_half_up(lr.macro_f1_mean, 3)
            text = f"Full\n{runtime_label(lr.time_ms_mean)}, LR {score:.3f}"
        else:
            text = f"{name}\n(dominated)\n{clock}" if dominated else f"{name}\n{clock}"
        callouts.append(ParetoCallout(key=key, text=text, dominated=dominated))
    return tuple(callouts)


def sii_span_label(estimates: tuple[SiiEstimate, ...]) -> str:
    """Range annotation for panel (c), printed at Table 5 precision."""
    values = [row.sii for row in estimates]
    lo = round_half_up(min(values), 3)
    hi = round_half_up(max(values), 3)
    return f"all $\\mathrm{{SII}}_{{ij}}<0$\n${lo:.3f}$ to ${hi:.3f}$\nsubstitutable"


def load_figure5_data(tables_dir: Path | None = None) -> Figure5Data:
    """Load the cached Pareto, Shapley, and SII tables.

    Parameters
    ----------
    tables_dir
        Directory that holds ``b1_pareto.csv``, ``b1_shapley_phi.csv``,
        ``b1_shapley_sii.csv``, and ``b1_shapley_v_empty.csv``. Defaults
        to the evaluation-cell bundle.

    Returns
    -------
    Figure5Data
        Thirty subset rows (15 coalitions × RF and LR), eight φ
        estimates, twelve interaction indices, and two baselines.
    """
    root = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    pareto_path = root / "b1_pareto.csv"
    phi_path = root / "b1_shapley_phi.csv"
    sii_path = root / "b1_shapley_sii.csv"
    baseline_path = root / "b1_shapley_v_empty.csv"
    frames = {
        path.name: _read_table(path)
        for path in (pareto_path, phi_path, sii_path, baseline_path)
    }
    subsets = _parse_subsets(frames["b1_pareto.csv"])
    phi = _parse_phi(frames["b1_shapley_phi.csv"])
    sii = _parse_sii(frames["b1_shapley_sii.csv"])
    baselines = _parse_baselines(frames["b1_shapley_v_empty.csv"])
    _validate(subsets, phi, sii, baselines)
    logger.info(
        "Loaded Figure 5 cache: %d subsets, %d phi, %d SII",
        len(subsets),
        len(phi),
        len(sii),
    )
    return Figure5Data(subsets=subsets, phi=phi, sii=sii, baselines=baselines)


class CostAccuracyParetoFigure:
    """Three-panel Figure 5 for the cost–accuracy and Shapley audit.

    Parameters
    ----------
    data
        Cached tables. Loaded from the evaluation-cell bundle when omitted.
    style
        Canvas size and PDF padding.
    """

    def __init__(
        self,
        data: Figure5Data | None = None,
        style: Figure5Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure5_data()
        self.style = style if style is not None else Figure5Style()

    def build(self) -> plt.Figure:
        """Compose panels (a) Pareto, (b) φ, and (c) SII.

        Returns
        -------
        matplotlib.figure.Figure
            Figure with no suptitle. The caller closes it.
        """
        self._apply_style()
        style = self.style
        fig = plt.figure(figsize=(style.width_in, style.height_in))
        fig.patch.set_facecolor("white")
        outer = fig.add_gridspec(
            2,
            1,
            height_ratios=[1.38, 1.0],
            hspace=0.50,
            left=0.095,
            right=0.985,
            top=0.90,
            bottom=0.078,
        )
        lower = outer[1].subgridspec(
            1,
            2,
            wspace=0.62,
            width_ratios=[1.0, 1.32],
        )
        ax_a = fig.add_subplot(outer[0])
        ax_b = fig.add_subplot(lower[0, 0])
        ax_c = fig.add_subplot(lower[0, 1])
        self._draw_pareto(ax_a)
        self._draw_phi(ax_b)
        self._draw_sii(ax_c)
        self._panel_letter(ax_a, "(a)")
        self._panel_letter(ax_b, "(b)")
        self._panel_letter(ax_c, "(c)")
        logger.info(
            "Built Figure 5 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_5.pdf``.

        Returns
        -------
        pathlib.Path
            ``path`` after a successful write.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure = self.build()
        try:
            figure.savefig(
                path,
                format="pdf",
                bbox_inches="tight",
                pad_inches=self.style.pad_inches,
                facecolor="white",
                dpi=self.style.dpi,
            )
        finally:
            plt.close(figure)
        logger.info("Wrote %s", path)
        return path

    def _draw_pareto(self, ax: plt.Axes) -> None:
        rows = self.data.subsets
        ax.set_xscale("log")
        for model, marker in ((_RF, "o"), (_LR, "s")):
            off = [row for row in rows if row.model == model and not row.on_pareto_front]
            if off:
                ax.scatter(
                    [row.time_ms_mean for row in off],
                    [row.macro_f1_mean for row in off],
                    s=18,
                    marker=marker,
                    c=_OFF_FRONT,
                    linewidths=0.4,
                    edgecolors="#8e8e8e",
                    zorder=3,
                )
        for model, linestyle in ((_RF, "solid"), (_LR, (0, (3.2, 1.5)))):
            front = sorted(
                (row for row in rows if row.model == model and row.on_pareto_front),
                key=lambda row: row.time_ms_mean,
            )
            ax.plot(
                [row.time_ms_mean for row in front],
                [row.macro_f1_mean for row in front],
                color=_INK,
                linestyle=linestyle,
                linewidth=1.0,
                zorder=2,
                solid_capstyle="round",
            )
        for model, marker, face in (
            (_RF, "o", _INK),
            (_LR, "s", "white"),
        ):
            front = [row for row in rows if row.model == model and row.on_pareto_front]
            ax.scatter(
                [row.time_ms_mean for row in front],
                [row.macro_f1_mean for row in front],
                s=28,
                marker=marker,
                c=face,
                linewidths=0.7,
                edgecolors=_INK,
                zorder=4,
            )
        self._pareto_connectors(ax)
        self._pareto_callouts(ax)
        ax.set_xlim(6.5, 18000.0)
        ax.set_ylim(0.62, 1.085)
        ax.set_xticks([10, 100, 1000, 10000])
        ax.set_xticklabels([r"$10^{1}$", r"$10^{2}$", r"$10^{3}$", r"$10^{4}$"])
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12))
        ax.set_yticks([0.70, 0.80, 0.90, 1.00])
        ax.set_xlabel("Mean time per series (ms)", fontsize=8.0, color=_INK, labelpad=3)
        ax.set_ylabel("Macro-F1", fontsize=8.0, color=_INK, labelpad=3)
        ax.grid(True, which="major", axis="both", linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)
        ax.tick_params(axis="both", which="major", labelsize=7.0, length=2.6, width=0.5, colors=_INK)
        ax.tick_params(axis="x", which="minor", length=1.6, width=0.4, colors=_INK)
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color=_INK,
                linewidth=1.0,
                markerfacecolor=_INK,
                markeredgecolor=_INK,
                markersize=4.6,
                label="RF Pareto",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color=_INK,
                linewidth=1.0,
                linestyle=(0, (3.2, 1.5)),
                markerfacecolor="white",
                markeredgecolor=_INK,
                markersize=4.4,
                label="LR Pareto",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=_OFF_FRONT,
                markeredgecolor="#8e8e8e",
                markersize=4.2,
                label="Off front",
            ),
        ]
        legend = ax.legend(
            handles=handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.012),
            ncol=3,
            frameon=False,
            fontsize=6.4,
            handlelength=1.8,
            columnspacing=1.05,
            borderaxespad=0.0,
        )
        for text in legend.get_texts():
            text.set_color(_INK)

    def _pareto_connectors(self, ax: plt.Axes) -> None:
        """Tie RF and LR markers when a labeled subset splits them vertically."""
        for key in ("trans", "sim", "prox", "vis+prox", "full"):
            pair = [row for row in self.data.subsets if row.key == key]
            ys = [row.macro_f1_mean for row in pair]
            if max(ys) - min(ys) < 0.02:
                continue
            ax.plot(
                [pair[0].time_ms_mean, pair[0].time_ms_mean],
                ys,
                color="#d5d5d5",
                linewidth=0.7,
                zorder=1,
                solid_capstyle="round",
            )

    def _pareto_callouts(self, ax: plt.Axes) -> None:
        by_key: dict[str, list[SubsetPoint]] = {}
        for row in self.data.subsets:
            by_key.setdefault(row.key, []).append(row)
        for callout in pareto_callouts(self.data.subsets):
            x_text, y_text, ha, va, prefer = _CALLOUT_LAYOUT[callout.key]
            target = _callout_target(by_key[callout.key], prefer)
            ax.annotate(
                callout.text,
                xy=target,
                xytext=(x_text, y_text),
                textcoords="data",
                ha=ha,
                va=va,
                fontsize=6.3,
                color=_INK,
                linespacing=0.95,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#9a9a9a",
                    "lw": 0.45,
                    "shrinkA": 0.0,
                    "shrinkB": 2.5,
                },
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"},
                zorder=6,
                annotation_clip=False,
            )

    def _draw_phi(self, ax: plt.Axes) -> None:
        families = FAMILY_PUBLICATION_ORDER
        x = np.arange(len(families), dtype=float)
        width = 0.36
        for index, model in enumerate(_MODELS):
            estimates = [_phi_for(self.data.phi, model, family) for family in families]
            values = np.array([row.phi for row in estimates], dtype=float)
            lo = np.array([row.ci_low for row in estimates], dtype=float)
            hi = np.array([row.ci_high for row in estimates], dtype=float)
            yerr = np.vstack([values - lo, hi - values])
            offset = -width / 2 if model == _RF else width / 2
            colors = [FAMILY_COLORS[family] for family in families]
            if model == _RF:
                ax.bar(
                    x + offset,
                    values,
                    width=width * 0.92,
                    color=colors,
                    edgecolor=colors,
                    linewidth=0.4,
                    zorder=3,
                    label="RF",
                )
            else:
                ax.bar(
                    x + offset,
                    values,
                    width=width * 0.92,
                    facecolor="white",
                    edgecolor=colors,
                    hatch="///",
                    linewidth=0.8,
                    zorder=3,
                    label="LR",
                )
            ax.errorbar(
                x + offset,
                values,
                yerr=yerr,
                fmt="none",
                ecolor=_INK,
                elinewidth=0.6,
                capsize=2.0,
                capthick=0.6,
                zorder=4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [family_label(family) for family in families],
            fontsize=6.5,
            rotation=28,
            rotation_mode="anchor",
            ha="right",
            va="top",
        )
        for tick, family in zip(ax.get_xticklabels(), families):
            tick.set_color(FAMILY_COLORS[family])
        ax.set_xlim(-0.55, len(families) - 0.45)
        ax.set_ylim(0.0, 0.40)
        ax.set_ylabel(r"Shapley $\phi_i$ (Macro-F1)", fontsize=8.0, color=_INK, labelpad=3)
        ax.yaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=_INK, linewidth=0.5, zorder=2)
        self._despine(ax)
        ax.tick_params(axis="y", labelsize=7.0, length=2.6, width=0.5, colors=_INK)
        ax.tick_params(axis="x", length=0, pad=2)
        legend = ax.legend(
            handles=[
                Patch(facecolor="#777777", edgecolor="#777777", label="RF"),
                Patch(facecolor="white", edgecolor=_INK, hatch="///", label="LR"),
            ],
            title=r"95% CI, $B=1000$",
            frameon=False,
            fontsize=6.3,
            title_fontsize=6.0,
            loc="upper right",
            borderaxespad=0.15,
            handlelength=1.4,
        )
        legend.get_title().set_color(_MUTED)
        for text in legend.get_texts():
            text.set_color(_INK)

    def _draw_sii(self, ax: plt.Axes) -> None:
        pairs = _pair_order()
        y = np.arange(len(pairs), dtype=float)
        height = 0.34
        for model, offset, face in (
            (_RF, height / 2, _INK),
            (_LR, -height / 2, "white"),
        ):
            values = np.array(
                [_sii_for(self.data.sii, model, pair).sii for pair in pairs],
                dtype=float,
            )
            if model == _RF:
                ax.barh(
                    y + offset,
                    values,
                    height=height * 0.88,
                    color=face,
                    edgecolor=face,
                    linewidth=0.4,
                    zorder=3,
                    label="RF",
                )
            else:
                ax.barh(
                    y + offset,
                    values,
                    height=height * 0.88,
                    facecolor=face,
                    edgecolor=_INK,
                    hatch="///",
                    linewidth=0.7,
                    zorder=3,
                    label="LR",
                )
        ax.axvline(0.0, color=_INK, linewidth=0.8, zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [_sii_for(self.data.sii, _RF, pair).display_name for pair in pairs],
            fontsize=6.2,
            color=_INK,
        )
        ax.set_ylim(-0.55, len(pairs) - 0.45)
        # Positive gutter keeps the zero reference inside the axes and holds
        # the range note clear of every bar (all SII are left of zero).
        ax.set_xlim(-0.40, 0.34)
        ax.set_xticks([-0.30, -0.20, -0.10, 0.0])
        ax.set_xticklabels([r"$-0.30$", r"$-0.20$", r"$-0.10$", r"$0$"])
        ax.set_xlabel(r"$\mathrm{SII}_{ij}$ (Macro-F1)", fontsize=8.0, color=_INK, labelpad=3)
        ax.xaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)
        ax.tick_params(axis="x", labelsize=7.0, length=2.6, width=0.5, colors=_INK)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.invert_yaxis()
        ax.text(
            0.045,
            0.5 * (len(pairs) - 1),
            sii_span_label(self.data.sii),
            ha="left",
            va="center",
            fontsize=6.1,
            color=_INK,
            linespacing=1.05,
            clip_on=False,
            zorder=5,
        )
        legend = ax.legend(
            handles=[
                Patch(facecolor=_INK, edgecolor=_INK, label="RF"),
                Patch(facecolor="white", edgecolor=_INK, hatch="///", label="LR"),
            ],
            frameon=False,
            fontsize=6.3,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.012),
            borderaxespad=0.0,
            handlelength=1.4,
            ncol=2,
        )
        for text in legend.get_texts():
            text.set_color(_INK)

    def _panel_letter(self, ax: plt.Axes, letter: str) -> None:
        ax.text(
            0.0,
            1.16,
            letter,
            transform=ax.transAxes,
            fontsize=9.0,
            fontweight="bold",
            color=_INK,
            ha="left",
            va="bottom",
            clip_on=False,
            zorder=6,
        )

    def _despine(self, ax: plt.Axes) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_INK)
            ax.spines[side].set_linewidth(0.6)

    def _apply_style(self) -> None:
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
        plt.rcParams["hatch.linewidth"] = 0.5


def _callout_target(rows: list[SubsetPoint], prefer: str) -> tuple[float, float]:
    by_model = {row.model: row for row in rows}
    if prefer == "mid":
        y = 0.5 * (
            by_model[_RF].macro_f1_mean + by_model[_LR].macro_f1_mean
        )
        return by_model[_RF].time_ms_mean, y
    model = _RF if prefer == "rf" else _LR
    row = by_model[model]
    return row.time_ms_mean, row.macro_f1_mean


def _phi_for(estimates: tuple[PhiEstimate, ...], model: str, family: str) -> PhiEstimate:
    matches = [row for row in estimates if row.model == model and row.family == family]
    if len(matches) != 1:
        raise ValueError(f"Expected one φ row for {model} / {family}, found {len(matches)}.")
    return matches[0]


def _sii_for(estimates: tuple[SiiEstimate, ...], model: str, pair: str) -> SiiEstimate:
    matches = [row for row in estimates if row.model == model and row.pair == pair]
    if len(matches) != 1:
        raise ValueError(f"Expected one SII row for {model} / {pair}, found {len(matches)}.")
    return matches[0]


def _pair_order() -> tuple[str, ...]:
    """Six pairs in Table 5 order, which is publication-order combinations."""
    keys: list[str] = []
    ordered = FAMILY_PUBLICATION_ORDER
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            keys.append(f"{FAMILY_SHORT[left]}+{FAMILY_SHORT[right]}")
    return tuple(keys)


def _pair_families(pair: str) -> tuple[str, str]:
    left_short, right_short = pair.split("+", 1)
    try:
        return _FAMILY_FROM_SHORT[left_short], _FAMILY_FROM_SHORT[right_short]
    except KeyError as exc:
        raise ValueError(f"Unknown SII pair key {pair!r}.") from exc


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing cached table: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{path.name} is empty.")
    return frame


def _parse_families(raw: object) -> tuple[str, ...]:
    parsed = ast.literal_eval(str(raw))
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"Expected a list of family ids, got {raw!r}.")
    return tuple(parsed)


def _parse_subsets(frame: pd.DataFrame) -> tuple[SubsetPoint, ...]:
    _require_columns(
        frame,
        (
            "label",
            "families",
            "model",
            "macro_f1_mean",
            "macro_f1_std",
            "time_ms_mean",
            "time_ms_std",
            "on_pareto_front",
        ),
    )
    rows: list[SubsetPoint] = []
    for record in frame.to_dict(orient="records"):
        rows.append(
            SubsetPoint(
                key=str(record["label"]),
                families=_parse_families(record["families"]),
                model=str(record["model"]),
                macro_f1_mean=float(record["macro_f1_mean"]),
                macro_f1_std=float(record["macro_f1_std"]),
                time_ms_mean=float(record["time_ms_mean"]),
                time_ms_std=float(record["time_ms_std"]),
                on_pareto_front=bool(record["on_pareto_front"]),
            )
        )
    return tuple(rows)


def _parse_phi(frame: pd.DataFrame) -> tuple[PhiEstimate, ...]:
    _require_columns(
        frame,
        ("model", "family", "shapley_phi", "ci_low", "ci_high", "n_bootstrap"),
    )
    rows = [
        PhiEstimate(
            model=str(record["model"]),
            family=str(record["family"]),
            phi=float(record["shapley_phi"]),
            ci_low=float(record["ci_low"]),
            ci_high=float(record["ci_high"]),
            n_bootstrap=int(record["n_bootstrap"]),
        )
        for record in frame.to_dict(orient="records")
    ]
    return tuple(rows)


def _parse_sii(frame: pd.DataFrame) -> tuple[SiiEstimate, ...]:
    _require_columns(frame, ("model", "pair", "sii"))
    rows: list[SiiEstimate] = []
    for record in frame.to_dict(orient="records"):
        pair = str(record["pair"])
        rows.append(
            SiiEstimate(
                model=str(record["model"]),
                pair=pair,
                families=_pair_families(pair),
                sii=float(record["sii"]),
            )
        )
    return tuple(rows)


def _parse_baselines(frame: pd.DataFrame) -> tuple[CoalitionBaseline, ...]:
    _require_columns(frame, ("model", "v_empty", "v_full"))
    return tuple(
        CoalitionBaseline(
            model=str(record["model"]),
            v_empty=float(record["v_empty"]),
            v_full=float(record["v_full"]),
        )
        for record in frame.to_dict(orient="records")
    )


def _validate(
    subsets: tuple[SubsetPoint, ...],
    phi: tuple[PhiEstimate, ...],
    sii: tuple[SiiEstimate, ...],
    baselines: tuple[CoalitionBaseline, ...],
) -> None:
    if len(subsets) != 30:
        raise ValueError(f"Expected 30 subset rows (15 × 2 models), found {len(subsets)}.")
    keys = {row.key for row in subsets}
    if len(keys) != 15:
        raise ValueError(f"Expected 15 non-empty subsets, found {len(keys)}.")
    for key in keys:
        models = {row.model for row in subsets if row.key == key}
        if models != set(_MODELS):
            raise ValueError(f"Subset {key!r} is missing a model: {sorted(models)}.")
        times = {round(row.time_ms_mean, 6) for row in subsets if row.key == key}
        if len(times) != 1:
            raise ValueError(f"Subset {key!r} has model-dependent runtimes: {times}.")
    if len(phi) != 8 or len(sii) != 12 or len(baselines) != 2:
        raise ValueError(
            f"Expected 8 φ, 12 SII, and 2 baselines; got {len(phi)}, {len(sii)}, {len(baselines)}."
        )
    if any(row.n_bootstrap != 1000 for row in phi):
        raise ValueError("Shapley intervals must be the cached B=1000 bootstrap.")
    if any(row.sii >= 0.0 for row in sii):
        raise ValueError("Every cached SII must be strictly negative.")
    if any(row.ci_low > row.phi or row.phi > row.ci_high for row in phi):
        raise ValueError("A Shapley point estimate falls outside its bootstrap interval.")


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Cached table is missing columns: {', '.join(missing)}")
