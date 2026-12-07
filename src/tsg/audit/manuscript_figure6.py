"""Manuscript Figure 6: surrogate decomposition, AUROC, and dHVG irreversibility.

Panels follow Section 4.3, the Figure 6 caption, and Table 6. Values are
read from the cached N=1500 / SNR=20 dB surrogate tables. This module does
not resynthesize surrogates or refit classifiers.

Panel (a) draws the Random Forest telescoping split of Eqs. (6)--(7).
Panel (b) draws the Random Forest Original-versus-IAAFT AUROC in Table 6,
Panel B. Logistic-regression rows stay in the cache so the Panel A check
can cover both classifiers. Regime names come from
:mod:`tsg.audit.publication_labels`. Family colors are the Fig. S7 palette
in :data:`tsg.audit.plotting.FAMILY_COLORS`, with black for the full matrix.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator

from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import family_label, regime_label

logger = logging.getLogger(__name__)

_INK = "#222222"
_MUTED = "#5c5c5c"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_RF = "random_forest"

# Table 6 row and column order (Visibility, Transition, Proximity, Similarity, Full).
TABLE6_VIEWS: tuple[str, ...] = (
    "visibility",
    "transition",
    "proximity",
    "similarity",
    "full",
)
TABLE6_REGIMES: tuple[str, ...] = (
    "white_noise",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "henon",
    "logistic",
)

# Component hues stay off the Fig. S7 family palette.
_COMPONENT_COLORS = {
    "f1_shuf": "#d5d5d5",
    "delta_lin": "#2f6f7e",
    "delta_iaaft_ft": "#c4a35a",
    "delta_nl": "#8f2d2d",
}
_COMPONENTS: tuple[tuple[str, str], ...] = (
    ("f1_shuf", r"$\mathrm{F1}_{\mathrm{shuf}}$"),
    ("delta_lin", r"$\Delta_{\mathrm{lin}}$"),
    ("delta_iaaft_ft", r"$\Delta_{(\mathrm{IAAFT}-\mathrm{FT})}$"),
    ("delta_nl", r"$\Delta_{\mathrm{NL}}$"),
)
_SIGNED_KEYS = frozenset({"delta_lin", "delta_iaaft_ft", "delta_nl"})
_BAR_CENTERS = (-0.30, -0.10, 0.10, 0.30)
_BAR_WIDTH = 0.16
_DIAMOND_DX = 0.48

_KIND_ORDER = ("original", "shuffled", "ft", "iaaft")
_KIND_LABELS = {
    "original": "Original",
    "shuffled": "Shuffled",
    "ft": "FT",
    "iaaft": "IAAFT",
}
_KIND_COLORS = {
    "original": "#222222",
    "shuffled": "#b0b0b0",
    "ft": "#2f6f7e",
    "iaaft": "#8c6239",
}
_P_THRESHOLD = Decimal("0.0001")
_JITTER_SEED = 6


@dataclass(frozen=True)
class Figure6Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the class text width.
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Raster fallback. The figure itself is vector.
    """

    width_in: float = 6.48
    height_in: float = 7.18
    pad_inches: float = 0.06
    dpi: int = 300


@dataclass(frozen=True)
class DecompositionCell:
    """One family--classifier row of the additive Macro-F1 split.

    Tokens keep the CSV decimal text so Table 6 rounding does not pass
    through a binary float.
    """

    family: str
    model: str
    f1_orig: str
    f1_shuf: str
    f1_ft: str
    f1_iaaft: str
    delta_t: str
    delta_lin: str
    delta_iaaft_ft: str
    delta_nl: str

    def token(self, key: str) -> str:
        """Return the CSV decimal for ``key``."""
        return str(getattr(self, key))

    def value(self, key: str) -> float:
        """Return ``key`` as a float for bar geometry."""
        return float(self.token(key))


@dataclass(frozen=True)
class AurocCell:
    """Original-versus-IAAFT AUROC for one regime, view, and classifier."""

    regime: str
    family: str
    model: str
    auroc: str

    @property
    def value(self) -> float:
        """AUROC as a float."""
        return float(self.auroc)


@dataclass(frozen=True)
class KlSample:
    """One directed-HVG divergence on one realization."""

    regime: str
    kind: str
    value: float


@dataclass(frozen=True)
class IrreversibilityCell:
    """Original-versus-IAAFT summary for ``D_KL`` on one regime."""

    regime: str
    median_original: str
    median_iaaft: str
    p_value: str

    @property
    def significant(self) -> bool:
        """True when the paired test is below the Table 6 threshold."""
        return Decimal(self.p_value) < _P_THRESHOLD


@dataclass(frozen=True)
class Figure6Data:
    """Cached RQ3 tables behind Figure 6."""

    decomposition: tuple[DecompositionCell, ...]
    auroc: tuple[AurocCell, ...]
    kl: tuple[KlSample, ...]
    irreversibility: tuple[IrreversibilityCell, ...]

    def decomposition_cell(self, family: str, model: str) -> DecompositionCell:
        """Return the unique decomposition row for ``family`` and ``model``."""
        matches = [
            row
            for row in self.decomposition
            if row.family == family and row.model == model
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one decomposition row for {family}/{model}")
        return matches[0]

    def auroc_cell(self, regime: str, family: str, model: str = _RF) -> AurocCell:
        """Return the unique AUROC row for a regime and a family view."""
        matches = [
            row
            for row in self.auroc
            if row.regime == regime and row.family == family and row.model == model
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one AUROC row for {regime}/{family}/{model}")
        return matches[0]

    def kl_values(self, regime: str, kind: str) -> np.ndarray:
        """Return the ``R`` divergences of one regime and surrogate kind."""
        values = [row.value for row in self.kl if row.regime == regime and row.kind == kind]
        if len(values) != 20:
            raise ValueError(f"{regime}/{kind} has {len(values)} KL samples, expected 20")
        return np.asarray(values, dtype=float)

    def irreversibility_cell(self, regime: str) -> IrreversibilityCell:
        """Return the Original-versus-IAAFT KL summary for ``regime``."""
        matches = [row for row in self.irreversibility if row.regime == regime]
        if len(matches) != 1:
            raise KeyError(f"expected one irreversibility row for {regime}")
        return matches[0]


def default_tables_dir() -> Path:
    """Return the N=1500 / SNR=20 dB paper-bundle table directory."""
    return (
        Path(__file__).resolve().parents[3]
        / "outputs"
        / "n1500_snr20_bundle"
        / "paper_bundle"
        / "tables"
    )


def round_panel_a(token: str) -> Decimal:
    """Round a Panel A entry the way Table 6 does.

    The manuscript rounds half away from zero to four decimal places and
    then to three. One three-decimal step does not reproduce Transition's
    RF linear term (``0.532468801`` prints as ``+0.533``).

    Parameters
    ----------
    token
        Decimal text as stored in the cache, not a binary float.

    Returns
    -------
    decimal.Decimal
        Value quantized to three decimal places.
    """
    four = Decimal(token).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return four.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def format_panel_a(token: str, *, signed: bool) -> str:
    """Format a Panel A number, with a leading plus on positive increments."""
    value = round_panel_a(token)
    text = f"{value:.3f}"
    if signed and value > 0:
        return f"+{text}"
    return text


def round_panel_b_auroc(token: str) -> Decimal:
    """Round an AUROC half-to-even, as printed to three decimals in Panel B."""
    return Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)


def format_panel_b_auroc(token: str) -> str:
    """Return the three-decimal Panel B AUROC string."""
    return f"{round_panel_b_auroc(token):.3f}"


def round_panel_b_median(token: str) -> Decimal:
    """Round a Panel B median half away from zero to four decimals."""
    return Decimal(token).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def format_panel_b_median(token: str) -> str:
    """Return the four-decimal Panel B median string."""
    return f"{round_panel_b_median(token):.4f}"


def format_panel_b_p(token: str) -> str:
    """Return the Panel B ``p``-value string, or ``<10^{-4}`` below the cutoff."""
    if Decimal(token) < _P_THRESHOLD:
        return r"<10^{-4}"
    three = Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{three:.3f}"


def view_name(view: str) -> str:
    """Table 2 family name, or ``Full`` for the joint matrix."""
    if view == "full":
        return "Full"
    return family_label(view)


def view_color(view: str) -> str:
    """Fig. S7 family color, or black for the full matrix."""
    if view == "full":
        return _FULL
    return FAMILY_COLORS[view]


def regime_tick(regime_id: str) -> str:
    """Two-line Table 1 name that fits a seven-regime axis."""
    label = regime_label(regime_id)
    if label == "Full logistic map":
        return "Full logistic\nmap"
    if " " in label:
        head, tail = label.rsplit(" ", 1)
        return f"{head}\n{tail}"
    return label


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source.name} is missing columns {missing}")


def _check_telescoping(row: DecompositionCell) -> None:
    total = (
        Decimal(row.f1_shuf)
        + Decimal(row.delta_lin)
        + Decimal(row.delta_iaaft_ft)
        + Decimal(row.delta_nl)
    )
    gap = abs(total - Decimal(row.f1_orig))
    if gap > Decimal("1e-8"):
        raise ValueError(
            f"{row.family}/{row.model} does not telescope: "
            f"sum={total} orig={row.f1_orig} gap={gap}"
        )


def load_figure6_data(tables_dir: Path | None = None) -> Figure6Data:
    """Load the cached RQ3 tables used by Figure 6 and Table 6.

    Parameters
    ----------
    tables_dir
        Directory that holds the ``b2_surr_*.csv`` exports. Defaults to the
        N=1500 / SNR=20 dB paper bundle.

    Returns
    -------
    Figure6Data
        Decomposition, binary AUROC, per-realization divergences, and the
        paired Original-versus-IAAFT summaries.

    Raises
    ------
    ValueError
        If a required column is absent, a cell is duplicated, or a
        decomposition row breaks the telescoping identity.
    """
    directory = default_tables_dir() if tables_dir is None else Path(tables_dir)
    decomposed = pd.read_csv(directory / "b2_surr_delta_T_decomposed.csv", dtype=str)
    auroc = pd.read_csv(directory / "b2_surr_auroc_binary.csv", dtype=str)
    summary = pd.read_csv(directory / "b2_surr_dhvg_irreversibility.csv", dtype=str)
    # ``regime`` in the long file is the macro-group. The regime id is ``dataset_id``.
    long = pd.read_csv(directory / "b2_surr_dhvg_irreversibility_long.csv", dtype=str)
    _require_columns(
        decomposed,
        (
            "family",
            "model",
            "macro_f1_original",
            "macro_f1_shuffled",
            "macro_f1_ft",
            "macro_f1_iaaft",
            "delta_T",
            "delta_linear",
            "delta_iaaft_minus_ft",
            "delta_nonlinear",
        ),
        directory / "b2_surr_delta_T_decomposed.csv",
    )
    _require_columns(
        auroc,
        ("regime", "family", "model", "auroc_mean"),
        directory / "b2_surr_auroc_binary.csv",
    )
    _require_columns(
        summary,
        ("regime", "metric", "contrast", "median_original", "median_surrogate", "p_value"),
        directory / "b2_surr_dhvg_irreversibility.csv",
    )
    _require_columns(
        long,
        ("dataset_id", "surrogate_kind", "kl_inout"),
        directory / "b2_surr_dhvg_irreversibility_long.csv",
    )

    decomposition: list[DecompositionCell] = []
    for record in decomposed.to_dict(orient="records"):
        row = DecompositionCell(
            family=str(record["family"]),
            model=str(record["model"]),
            f1_orig=str(record["macro_f1_original"]),
            f1_shuf=str(record["macro_f1_shuffled"]),
            f1_ft=str(record["macro_f1_ft"]),
            f1_iaaft=str(record["macro_f1_iaaft"]),
            delta_t=str(record["delta_T"]),
            delta_lin=str(record["delta_linear"]),
            delta_iaaft_ft=str(record["delta_iaaft_minus_ft"]),
            delta_nl=str(record["delta_nonlinear"]),
        )
        _check_telescoping(row)
        decomposition.append(row)

    auroc_rows = [
        AurocCell(
            regime=str(record["regime"]),
            family=str(record["family"]),
            model=str(record["model"]),
            auroc=str(record["auroc_mean"]),
        )
        for record in auroc.to_dict(orient="records")
        if str(record["family"]) in TABLE6_VIEWS
    ]
    kl_rows = [
        KlSample(
            regime=str(record["dataset_id"]),
            kind=str(record["surrogate_kind"]),
            value=float(record["kl_inout"]),
        )
        for record in long.to_dict(orient="records")
    ]
    irr_rows = [
        IrreversibilityCell(
            regime=str(record["regime"]),
            median_original=str(record["median_original"]),
            median_iaaft=str(record["median_surrogate"]),
            p_value=str(record["p_value"]),
        )
        for record in summary.to_dict(orient="records")
        if str(record["metric"]) == "dHVG__kl_inout" and str(record["contrast"]) == "iaaft"
    ]
    data = Figure6Data(
        decomposition=tuple(decomposition),
        auroc=tuple(auroc_rows),
        kl=tuple(kl_rows),
        irreversibility=tuple(irr_rows),
    )
    for family in TABLE6_VIEWS:
        for model in (_RF, "logistic"):
            data.decomposition_cell(family, model)
    for regime in TABLE6_REGIMES:
        for family in TABLE6_VIEWS:
            data.auroc_cell(regime, family)
        for kind in _KIND_ORDER:
            data.kl_values(regime, kind)
        data.irreversibility_cell(regime)
    logger.info(
        "Loaded Figure 6 cache: %d decomposition rows, %d AUROC rows, %d KL samples",
        len(data.decomposition),
        len(data.auroc),
        len(data.kl),
    )
    return data


class SurrogateDecompositionFigure:
    """Three-panel Figure 6 for the RQ3 surrogate audit."""

    def __init__(
        self,
        data: Figure6Data | None = None,
        style: Figure6Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure6_data()
        self.style = style or Figure6Style()

    def build(self) -> plt.Figure:
        """Return the figure with no global title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        self._apply_style()
        style = self.style
        fig = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        grid = fig.add_gridspec(
            3,
            1,
            height_ratios=[1.18, 1.02, 1.22],
            hspace=0.56,
            left=0.145,
            right=0.985,
            top=0.955,
            bottom=0.055,
        )
        ax_a = fig.add_subplot(grid[0])
        ax_b = fig.add_subplot(grid[1])
        ax_c = fig.add_subplot(grid[2])
        self._draw_decomposition(ax_a)
        self._draw_auroc(ax_b)
        self._draw_kl(ax_c)
        self._panel_letter(ax_a, "(a)")
        self._panel_letter(ax_b, "(b)")
        self._panel_letter(ax_c, "(c)")
        logger.info(
            "Built Figure 6 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_6.pdf``.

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

    def _draw_decomposition(self, ax: plt.Axes) -> None:
        rows = [self.data.decomposition_cell(view, _RF) for view in TABLE6_VIEWS]
        for index, row in enumerate(rows):
            self._draw_waterfall(ax, index, row)
        ax.set_xlim(-0.62, 4.72)
        ax.set_ylim(0.0, 1.16)
        ax.set_xticks(list(range(len(TABLE6_VIEWS))))
        ax.set_xticklabels([view_name(view) for view in TABLE6_VIEWS])
        for tick, view in zip(ax.get_xticklabels(), TABLE6_VIEWS, strict=True):
            tick.set_color(view_color(view))
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_ylabel("RF Macro-F1", fontsize=8.0, color=_INK, labelpad=3)
        ax.yaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)
        ax.tick_params(axis="y", labelsize=7.0, length=2.6, width=0.5, colors=_INK, pad=2)
        ax.tick_params(axis="x", labelsize=7.0, length=0, pad=2)
        handles: list[Patch | Line2D] = [
            Patch(
                facecolor=_COMPONENT_COLORS[key],
                edgecolor="#4a4a4a",
                linewidth=0.4,
                label=label,
            )
            for key, label in _COMPONENTS
        ]
        handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color=_INK,
                linestyle="none",
                markersize=4.2,
                label=r"$\mathrm{F1}_{\mathrm{orig}}$",
            )
        )
        legend = ax.legend(
            handles=handles,
            frameon=False,
            fontsize=6.2,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.012),
            borderaxespad=0.0,
            ncol=5,
            handlelength=1.15,
            columnspacing=0.75,
            handletextpad=0.35,
        )
        for text in legend.get_texts():
            text.set_color(_INK)

    def _draw_waterfall(self, ax: plt.Axes, index: int, row: DecompositionCell) -> None:
        running = 0.0
        previous_right: float | None = None
        for center, (key, _label) in zip(_BAR_CENTERS, _COMPONENTS, strict=True):
            value = row.value(key)
            x_pos = index + center
            left = x_pos - _BAR_WIDTH / 2.0
            if previous_right is not None:
                ax.plot(
                    [previous_right, left],
                    [running, running],
                    color=_INK,
                    linewidth=0.55,
                    solid_capstyle="butt",
                    zorder=2,
                )
            negative = value < 0.0
            ax.bar(
                x_pos,
                value,
                bottom=running,
                width=_BAR_WIDTH,
                color=_COMPONENT_COLORS[key],
                edgecolor=_INK if negative else "#4a4a4a",
                linewidth=0.4,
                hatch="////" if negative else None,
                zorder=3,
            )
            if key == "f1_shuf":
                ax.text(
                    x_pos,
                    max(value * 0.50, 0.045),
                    format_panel_a(row.token(key), signed=False),
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    color=_INK,
                    zorder=5,
                )
            if negative:
                self._label_negative(ax, x_pos, running + value, running, row.token(key))
            running += value
            previous_right = x_pos + _BAR_WIDTH / 2.0
        diamond_x = index + _DIAMOND_DX
        ax.plot(
            [previous_right, diamond_x],
            [running, running],
            color=_INK,
            linewidth=0.55,
            zorder=2,
        )
        ax.scatter(
            [diamond_x],
            [running],
            marker="D",
            s=16,
            color=_INK,
            zorder=5,
        )
        ax.text(
            diamond_x,
            running + 0.030,
            format_panel_a(row.f1_orig, signed=False),
            ha="center",
            va="bottom",
            fontsize=6.0,
            color=_INK,
            zorder=5,
        )

    def _label_negative(
        self,
        ax: plt.Axes,
        x_pos: float,
        bottom: float,
        top: float,
        token: str,
    ) -> None:
        text = f"${format_panel_a(token, signed=True)}$"
        height = top - bottom
        bbox = {"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"}
        # A short negative step is covered by an interior label. Park that
        # label in the empty column under the step. A near-zero step gets a
        # leader into the same open region so the sign stays readable.
        if height < 0.03:
            ax.annotate(
                text,
                xy=(x_pos, top),
                xytext=(x_pos, bottom - 0.28),
                ha="center",
                va="top",
                fontsize=6.1,
                color=_INK,
                arrowprops={"arrowstyle": "-", "lw": 0.45, "color": _INK},
                bbox=bbox,
                annotation_clip=False,
                zorder=6,
            )
            return
        if height < 0.16:
            ax.text(
                x_pos,
                bottom - 0.016,
                text,
                ha="center",
                va="top",
                fontsize=6.1,
                color=_INK,
                zorder=6,
                bbox=bbox,
            )
            return
        ax.text(
            x_pos,
            0.5 * (bottom + top),
            text,
            ha="center",
            va="center",
            fontsize=6.1,
            color=_INK,
            zorder=6,
            bbox=bbox,
        )

    def _draw_auroc(self, ax: plt.Axes) -> None:
        width = 0.15
        offsets = (np.arange(len(TABLE6_VIEWS)) - (len(TABLE6_VIEWS) - 1) / 2.0) * width
        for regime_index, regime in enumerate(TABLE6_REGIMES):
            for offset, view in zip(offsets, TABLE6_VIEWS, strict=True):
                cell = self.data.auroc_cell(regime, view)
                ax.bar(
                    regime_index + offset,
                    cell.value,
                    width=width * 0.92,
                    color=view_color(view),
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=3,
                )
        ax.axhline(
            0.50,
            color=_INK,
            linewidth=0.75,
            linestyle=(0, (3.2, 1.5)),
            zorder=2,
        )
        ax.set_xlim(-0.55, 6.55)
        ax.set_ylim(0.0, 1.08)
        ax.set_xticks(list(range(len(TABLE6_REGIMES))))
        ax.set_xticklabels([regime_tick(regime) for regime in TABLE6_REGIMES])
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
        ax.set_ylabel("RF AUROC", fontsize=8.0, color=_INK, labelpad=3)
        ax.yaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)
        ax.tick_params(axis="y", labelsize=7.0, length=2.6, width=0.5, colors=_INK, pad=2)
        ax.tick_params(axis="x", labelsize=6.4, length=0, pad=1)
        for tick in ax.get_xticklabels():
            tick.set_color(_INK)
        handles: list[Patch | Line2D] = [
            Patch(
                facecolor=view_color(view),
                edgecolor="white",
                linewidth=0.4,
                label=view_name(view),
            )
            for view in TABLE6_VIEWS
        ]
        handles.append(
            Line2D(
                [0],
                [0],
                color=_INK,
                linewidth=0.8,
                linestyle=(0, (3.2, 1.5)),
                label=r"null $\mathrm{AUROC}=0.50$",
            )
        )
        legend = ax.legend(
            handles=handles,
            frameon=False,
            fontsize=6.2,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.012),
            borderaxespad=0.0,
            ncol=6,
            handlelength=1.2,
            columnspacing=0.7,
            handletextpad=0.35,
        )
        for text in legend.get_texts():
            text.set_color(_INK)

    def _draw_kl(self, ax: plt.Axes) -> None:
        offsets = {
            "original": -0.30,
            "shuffled": -0.10,
            "ft": 0.10,
            "iaaft": 0.30,
        }
        generator = np.random.default_rng(_JITTER_SEED)
        for regime_index, regime in enumerate(TABLE6_REGIMES):
            for kind in _KIND_ORDER:
                values = self.data.kl_values(regime, kind)
                position = regime_index + offsets[kind]
                q1, q3 = np.quantile(values, [0.25, 0.75])
                median = float(np.median(values))
                color = _KIND_COLORS[kind]
                ax.add_patch(
                    Rectangle(
                        (position - 0.075, float(q1)),
                        0.15,
                        float(q3 - q1),
                        facecolor=color,
                        edgecolor=color,
                        linewidth=0.4,
                        alpha=0.28,
                        zorder=2,
                    )
                )
                ax.plot(
                    [position, position],
                    [float(values.min()), float(values.max())],
                    color=color,
                    linewidth=0.7,
                    solid_capstyle="round",
                    zorder=2,
                    alpha=0.9,
                )
                jitter = generator.uniform(-0.040, 0.040, size=values.size)
                ax.scatter(
                    np.full(values.shape, position) + jitter,
                    values,
                    s=8 if kind == "original" else 6,
                    c=color,
                    alpha=0.82,
                    linewidths=0,
                    zorder=3,
                )
                ax.plot(
                    [position - 0.07, position + 0.07],
                    [median, median],
                    color=_INK,
                    linewidth=1.05,
                    solid_capstyle="butt",
                    zorder=4,
                )
            cell = self.data.irreversibility_cell(regime)
            if cell.significant:
                self._annotate_p(ax, regime_index)
        ax.set_yscale("log")
        ax.set_xlim(-0.55, 6.55)
        ax.set_ylim(4.5e-4, 0.92)
        ax.set_xticks(list(range(len(TABLE6_REGIMES))))
        ax.set_xticklabels([regime_tick(regime) for regime in TABLE6_REGIMES])
        ax.set_yticks([1e-3, 1e-2, 1e-1])
        ax.set_yticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12))
        ax.set_ylabel(r"$D_{\mathrm{KL}}^{(\mathrm{dHVG})}$", fontsize=8.0, color=_INK, labelpad=3)
        ax.yaxis.grid(True, which="major", linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)
        ax.tick_params(axis="y", which="major", labelsize=7.0, length=2.6, width=0.5, colors=_INK, pad=2)
        ax.tick_params(axis="y", which="minor", length=1.5, width=0.35, colors=_INK)
        ax.tick_params(axis="x", labelsize=6.4, length=0, pad=1)
        for tick in ax.get_xticklabels():
            tick.set_color(_INK)
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=_KIND_COLORS[kind],
                markeredgecolor="none",
                markersize=4.4,
                label=_KIND_LABELS[kind],
            )
            for kind in _KIND_ORDER
        ]
        legend = ax.legend(
            handles=handles,
            frameon=False,
            fontsize=6.2,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.012),
            borderaxespad=0.0,
            ncol=4,
            handlelength=1.0,
            columnspacing=0.8,
            handletextpad=0.3,
        )
        for text in legend.get_texts():
            text.set_color(_INK)

    def _annotate_p(self, ax: plt.Axes, regime_index: int) -> None:
        y_bar = 0.58
        arm = 0.34
        ax.plot(
            [
                regime_index - arm,
                regime_index - arm,
                regime_index + arm,
                regime_index + arm,
            ],
            [y_bar * 0.86, y_bar, y_bar, y_bar * 0.86],
            color=_INK,
            linewidth=0.55,
            solid_capstyle="butt",
            zorder=5,
            clip_on=False,
        )
        ax.text(
            regime_index,
            y_bar * 1.04,
            r"$p<10^{-4}$",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=_INK,
            zorder=6,
            clip_on=False,
        )

    def _panel_letter(self, ax: plt.Axes, letter: str) -> None:
        ax.text(
            0.0,
            1.20,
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
        plt.rcParams["hatch.linewidth"] = 0.45
