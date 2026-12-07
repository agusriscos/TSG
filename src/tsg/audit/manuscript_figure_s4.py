"""Supplementary Figure S4: baseline MMI versus discrete MMI.

Companion to manuscript Figure 4(a) and to Table S2 (Panel A) at the primary
cell (N = 1500, SNR = 20 dB, R = 20, n = 240). Baseline atoms are the
out-of-fold logistic predictive-MI decomposition in ``b1_pid.csv``. Discrete
MMI is Eq. (S26) applied to the mutual informations of the shared 3-bin PC1
joint already stored on the global rows of ``b1_pid_broja.csv`` — the same
joint BROJA decomposes in Figure 4(a). This module does not refit graphs,
classifiers, or PID, and it does not subtract atoms across estimators.

Stacked-bar order, pair order, atom hues, and the Figure 4(a) y-limit are
taken from :mod:`tsg.audit.manuscript_figure4`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory

from tsg.audit.information import mmi_decomposition
from tsg.audit.manuscript_figure4 import (
    _ATOM_COLORS,
    _ATOM_LABELS,
    _FONT,
    _INK,
    _MUTED,
    _PAIR_ABBREV,
    _SCOPE_ORDER,
    _nonnegative,
    _reveal_ticklabels,
    default_tables_dir,
    pairwise_scope_frame,
)
from tsg.audit.publication_labels import FAMILY_PUBLICATION_ORDER

logger = logging.getLogger(__name__)

# Table S2 (Panel A) prints thousandths. The cache must lie within this
# tolerance of every printed atom; bars are drawn from the cache itself.
_TABLE_TOLERANCE_BITS = 5e-4
_BASELINE_YMAX = 3.45
# Headroom inside the baseline axis so the zero-atom tag clears the tallest bar.
_BASELINE_LABEL_CLEARANCE = 0.18

# Thousandths printed in Table S2, Panel A: (family_i, family_j, I, R, U_i, U_j, S).
_TABLE_S2_PANEL_A: dict[str, tuple[tuple[str, str, float, float, float, float, float], ...]] = {
    "baseline": (
        ("visibility", "proximity", 3.041, 2.598, 0.000, 0.101, 0.342),
        ("visibility", "transition", 2.905, 2.465, 0.133, 0.000, 0.307),
        ("visibility", "similarity", 2.968, 2.598, 0.000, 0.072, 0.298),
        ("proximity", "transition", 2.948, 2.465, 0.234, 0.000, 0.249),
        ("proximity", "similarity", 3.007, 2.670, 0.029, 0.000, 0.308),
        ("transition", "similarity", 2.939, 2.465, 0.000, 0.205, 0.269),
    ),
    "discrete": (
        ("visibility", "proximity", 1.945, 0.890, 0.353, 0.000, 0.702),
        ("visibility", "transition", 1.393, 1.156, 0.087, 0.000, 0.150),
        ("visibility", "similarity", 1.852, 1.050, 0.193, 0.000, 0.609),
        ("proximity", "transition", 1.793, 0.890, 0.000, 0.267, 0.637),
        ("proximity", "similarity", 1.763, 0.890, 0.000, 0.160, 0.713),
        ("transition", "similarity", 1.839, 1.050, 0.106, 0.000, 0.683),
    ),
}

_PANEL_TITLE = {
    "baseline": "Baseline MMI\n(full descriptor space, OOF LR)",
    "discrete": "Discrete MMI\n(3-bin PC1)",
}
_MARGINAL_BOUND_BITS = float(np.log2(3.0))


@dataclass(frozen=True)
class FigureS4Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the class text width
        (192 mm paper, 13.7 mm margins, 164.6 mm of text).
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Raster fallback. Bars, rules, and type stay vector.
    """

    width_in: float = 6.48
    height_in: float = 4.62
    pad_inches: float = 0.06
    dpi: int = 300


@dataclass(frozen=True)
class PairAtoms:
    """One pairwise MMI decomposition, in bits.

    Attributes
    ----------
    family_i, family_j
        Publication-order family ids. ``i`` is the first-named family.
    mi_joint, redundancy, unique_i, unique_j, synergy
        Joint mutual information and the four MMI atoms. They satisfy
        ``mi_joint = redundancy + unique_i + unique_j + synergy``.
    """

    family_i: str
    family_j: str
    mi_joint: float
    redundancy: float
    unique_i: float
    unique_j: float
    synergy: float

    @property
    def collapsed_side(self) -> str:
        """Return ``"i"`` or ``"j"``, the unique atom Eq. (S26) sets to zero."""
        i_zero = self.unique_i <= _TABLE_TOLERANCE_BITS
        j_zero = self.unique_j <= _TABLE_TOLERANCE_BITS
        if i_zero and not j_zero:
            return "i"
        if j_zero and not i_zero:
            return "j"
        raise ValueError(
            f"{self.family_i}|{self.family_j} does not collapse exactly one unique "
            f"atom (U_i={self.unique_i}, U_j={self.unique_j})."
        )

    @property
    def collapsed_label(self) -> str:
        """Compact math tag naming the atom that is identically zero."""
        return r"$U_i=0$" if self.collapsed_side == "i" else r"$U_j=0$"

    @property
    def collapsed_color(self) -> str:
        """Atom hue of the collapsed unique term, matching the Figure 4 legend."""
        key = "unique_i" if self.collapsed_side == "i" else "unique_j"
        return _ATOM_COLORS[key]


@dataclass(frozen=True)
class FigureS4Data:
    """Cached Table S2 (Panel A) atoms and the Figure 4(a) bit ceiling."""

    baseline: tuple[PairAtoms, ...]
    discrete: tuple[PairAtoms, ...]
    discrete_ymax: float

    def atoms(self, estimator: str) -> tuple[PairAtoms, ...]:
        """Return the six pairs for ``baseline`` or ``discrete``."""
        if estimator == "baseline":
            return self.baseline
        if estimator == "discrete":
            return self.discrete
        raise KeyError(estimator)


def figure4_panel_a_ymax(pid: pd.DataFrame) -> float:
    """Return the shared y-limit of Figure 4(a), in bits.

    Figure 4 divides the tallest stacked BROJA bar across every scope by
    ``0.90``. Panel (b) of Figure S4 uses that same ceiling so a reader can
    compare discrete MMI with global BROJA without rescaling by eye.
    """
    tallest = 0.0
    for scope in _SCOPE_ORDER:
        pairs = pairwise_scope_frame(pid, scope)
        stacked = (
            _nonnegative(pairs["redundancy"])
            + _nonnegative(pairs["unique_i"])
            + _nonnegative(pairs["unique_j"])
            + _nonnegative(pairs["synergy"])
        )
        tallest = max(tallest, float(np.max(stacked)))
    if tallest <= 0.0:
        raise ValueError("BROJA pairwise bars are empty; cannot match Figure 4(a).")
    return tallest / 0.90


def load_figure_s4_data(tables_dir: Path | None = None) -> FigureS4Data:
    """Load baseline and discrete MMI from the Table S2 (Panel A) cache.

    Parameters
    ----------
    tables_dir
        Directory that holds ``b1_pid.csv`` and ``b1_pid_broja.csv``.
        Defaults to the N = 1500 / SNR = 20 dB paper bundle.

    Returns
    -------
    FigureS4Data
        Six baseline pairs, six discrete pairs, and the Figure 4(a) y-limit.
        Raises ``ValueError`` when a cached atom disagrees with the printed
        Table S2 thousandths by more than 0.0005 bits.
    """
    root = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    baseline_path = root / "b1_pid.csv"
    broja_path = root / "b1_pid_broja.csv"
    for path in (baseline_path, broja_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing cached RQ2 table: {path}")
    baseline_frame = pd.read_csv(baseline_path)
    broja_frame = pd.read_csv(broja_path)
    _require_columns(
        baseline_frame,
        ("family_i", "family_j", "mi_joint", "redundancy", "unique_i", "unique_j", "synergy"),
        baseline_path,
    )
    _require_columns(
        broja_frame,
        (
            "scope",
            "group",
            "family_i",
            "family_j",
            "estimator",
            "mi_i",
            "mi_j",
            "mi_joint",
            "redundancy",
            "unique_i",
            "unique_j",
            "synergy",
        ),
        broja_path,
    )
    baseline = _baseline_atoms(baseline_frame)
    discrete = _discrete_atoms(broja_frame)
    _assert_table_s2(baseline, "baseline")
    _assert_table_s2(discrete, "discrete")
    broja_only = broja_frame[broja_frame["estimator"].astype(str) == "broja"]
    ymax = figure4_panel_a_ymax(broja_only)
    logger.info(
        "Loaded Figure S4 from %s (discrete ylim 0–%.4f bits, Figure 4(a))",
        root,
        ymax,
    )
    return FigureS4Data(baseline=baseline, discrete=discrete, discrete_ymax=ymax)


def panel_note(estimator: str, atoms: tuple[PairAtoms, ...]) -> str:
    """Return the two-line note under a panel title.

    Both panels state the unique-atom collapse. Panel (a) adds the redundancy
    range. Panel (b) states, without a numeric difference, that redundancy and
    synergy are both inflated relative to BROJA on the same joint.
    """
    header = r"one unique atom $=0$ in every pair"
    if estimator == "baseline":
        return header + "\n" + rf"$R={_bit_span(atom.redundancy for atom in atoms)}$ bits"
    if estimator == "discrete":
        return header + "\n" + r"$R$ and $S$ both inflated vs. BROJA"
    raise KeyError(estimator)


class ManuscriptFigureS4:
    """Two-panel Figure S4 for the MMI estimators in Table S2 (Panel A)."""

    def __init__(
        self,
        data: FigureS4Data | None = None,
        style: FigureS4Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure_s4_data()
        self.style = style or FigureS4Style()

    def build(self) -> plt.Figure:
        """Return the figure with no Matplotlib suptitle.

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
            1,
            2,
            left=0.098,
            right=0.948,
            top=0.685,
            bottom=0.168,
            wspace=0.38,
        )
        ax_a = fig.add_subplot(grid[0, 0])
        ax_b = fig.add_subplot(grid[0, 1])
        self._draw_panel(
            ax_a,
            self.data.baseline,
            ylim=(0.0, _BASELINE_YMAX),
            marginal_bound=False,
        )
        self._draw_panel(
            ax_b,
            self.data.discrete,
            ylim=(0.0, self.data.discrete_ymax),
            marginal_bound=True,
        )
        self._heading(ax_a, "(a)", "baseline", self.data.baseline)
        self._heading(ax_b, "(b)", "discrete", self.data.discrete)
        self._atom_legend(fig)
        logger.info(
            "Built Figure S4 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S4.pdf``.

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

    def _draw_panel(
        self,
        ax: plt.Axes,
        atoms: tuple[PairAtoms, ...],
        *,
        ylim: tuple[float, float],
        marginal_bound: bool,
    ) -> None:
        redundancy = np.array([atom.redundancy for atom in atoms], dtype=float)
        unique_i = np.array([atom.unique_i for atom in atoms], dtype=float)
        unique_j = np.array([atom.unique_j for atom in atoms], dtype=float)
        synergy = np.array([atom.synergy for atom in atoms], dtype=float)
        # Display-clip only numerical dust. A true zero unique atom stays zero
        # and is named by the tag; it is not drawn as a sliver.
        redundancy = np.where(redundancy > 1e-8, redundancy, 0.0)
        unique_i = np.where(unique_i > 1e-8, unique_i, 0.0)
        unique_j = np.where(unique_j > 1e-8, unique_j, 0.0)
        synergy = np.where(synergy > 1e-8, synergy, 0.0)
        totals = redundancy + unique_i + unique_j + synergy
        if float(np.max(totals)) > ylim[1] - _BASELINE_LABEL_CLEARANCE:
            raise ValueError(
                f"Tallest bar {float(np.max(totals)):.4f} leaves no room for the "
                f"zero-atom tag under ylim {ylim[1]:.4f}."
            )
        x = np.arange(len(atoms), dtype=float)
        width = 0.78
        ax.bar(x, redundancy, width=width, color=_ATOM_COLORS["redundancy"], zorder=3)
        ax.bar(
            x,
            unique_i,
            width=width,
            bottom=redundancy,
            color=_ATOM_COLORS["unique_i"],
            zorder=3,
        )
        ax.bar(
            x,
            unique_j,
            width=width,
            bottom=redundancy + unique_i,
            color=_ATOM_COLORS["unique_j"],
            zorder=3,
        )
        ax.bar(
            x,
            synergy,
            width=width,
            bottom=redundancy + unique_i + unique_j,
            color=_ATOM_COLORS["synergy"],
            zorder=3,
        )
        if marginal_bound:
            # Dashed, and drawn under the bars, so it reads as the marginal
            # entropy bound in the gaps rather than as another gridline.
            ax.axhline(
                _MARGINAL_BOUND_BITS,
                color="#6e6e6e",
                linewidth=0.7,
                linestyle=(0, (3.0, 1.6)),
                zorder=1,
            )
            ax.text(
                1.012,
                _MARGINAL_BOUND_BITS,
                r"$\log_2 3$",
                transform=blended_transform_factory(ax.transAxes, ax.transData),
                ha="left",
                va="center",
                fontsize=7.0,
                color=_MUTED,
                clip_on=False,
                zorder=4,
            )
        gap = 0.020 * (ylim[1] - ylim[0])
        for xpos, height, atom in zip(x, totals, atoms):
            ax.text(
                xpos,
                float(height) + gap,
                atom.collapsed_label,
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=atom.collapsed_color,
                clip_on=False,
                zorder=5,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "pad": 0.12,
                    "boxstyle": "square",
                },
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [_pair_label(atom) for atom in atoms],
            fontsize=7.0,
            rotation=90,
            rotation_mode="anchor",
            ha="right",
            va="center",
            color=_INK,
        )
        ax.tick_params(axis="x", pad=1.5, length=2.4, width=0.5, color=_INK)
        _reveal_ticklabels(ax, axis="x")
        ax.set_xlim(-0.55, len(atoms) - 0.45)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.set_ylabel("Information (bits)", fontsize=8.0, color=_INK, labelpad=3)
        ax.yaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=_INK, linewidth=0.5, zorder=2)
        self._despine(ax)
        ax.tick_params(axis="y", labelsize=7.0, length=2.5, width=0.5, colors=_INK)

    def _heading(
        self,
        ax: plt.Axes,
        letter: str,
        estimator: str,
        atoms: tuple[PairAtoms, ...],
    ) -> None:
        ax.text(
            0.0,
            1.335,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=_INK,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            0.50,
            1.168,
            _PANEL_TITLE[estimator],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=_INK,
            linespacing=1.08,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            0.50,
            1.018,
            panel_note(estimator, atoms),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=_MUTED,
            linespacing=1.12,
            clip_on=False,
            zorder=6,
        )

    def _atom_legend(self, fig: plt.Figure) -> None:
        handles = [
            Patch(facecolor=_ATOM_COLORS[key], edgecolor="none", label=label)
            for key, label in _ATOM_LABELS
        ]
        legend = fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.995),
            ncol=4,
            frameon=False,
            fontsize=7.5,
            handlelength=1.15,
            handleheight=0.72,
            columnspacing=1.05,
            borderaxespad=0.0,
            handletextpad=0.45,
        )
        for text in legend.get_texts():
            text.set_color(_INK)
        fig.text(
            0.50,
            0.928,
            "Vis. = Visibility    Prox. = Proximity    Trans. = Transition    Sim. = Similarity",
            ha="center",
            va="top",
            fontsize=7.0,
            color=_MUTED,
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


def _baseline_atoms(frame: pd.DataFrame) -> tuple[PairAtoms, ...]:
    atoms: list[PairAtoms] = []
    for row in _ordered_pairs(frame):
        atoms.append(
            PairAtoms(
                family_i=str(row["family_i"]),
                family_j=str(row["family_j"]),
                mi_joint=float(row["mi_joint"]),
                redundancy=float(row["redundancy"]),
                unique_i=float(row["unique_i"]),
                unique_j=float(row["unique_j"]),
                synergy=float(row["synergy"]),
            )
        )
    return tuple(atoms)


def _discrete_atoms(broja: pd.DataFrame) -> tuple[PairAtoms, ...]:
    """MMI atoms of the global 3-bin PC1 joint that BROJA is given."""
    global_rows = broja[
        (broja["scope"].astype(str) == "global") & (broja["estimator"].astype(str) == "broja")
    ]
    atoms: list[PairAtoms] = []
    for row in _ordered_pairs(global_rows):
        redundancy, unique_i, unique_j, synergy = mmi_decomposition(
            float(row["mi_i"]),
            float(row["mi_j"]),
            float(row["mi_joint"]),
        )
        atoms.append(
            PairAtoms(
                family_i=str(row["family_i"]),
                family_j=str(row["family_j"]),
                mi_joint=float(row["mi_joint"]),
                redundancy=redundancy,
                unique_i=unique_i,
                unique_j=unique_j,
                synergy=synergy,
            )
        )
    return tuple(atoms)


def _ordered_pairs(frame: pd.DataFrame) -> list[pd.Series]:
    rows: list[pd.Series] = []
    for left, right in combinations(FAMILY_PUBLICATION_ORDER, 2):
        match = frame[
            (frame["family_i"].astype(str) == left) & (frame["family_j"].astype(str) == right)
        ]
        if len(match) != 1:
            raise ValueError(
                f"Expected one pair for {left}|{right}, found {len(match)}."
            )
        rows.append(match.iloc[0])
    return rows


def _assert_table_s2(atoms: tuple[PairAtoms, ...], estimator: str) -> None:
    expected = _TABLE_S2_PANEL_A[estimator]
    if len(atoms) != len(expected):
        raise ValueError(f"{estimator}: expected {len(expected)} pairs, found {len(atoms)}.")
    worst = 0.0
    for atom, row in zip(atoms, expected):
        if (atom.family_i, atom.family_j) != (row[0], row[1]):
            raise ValueError(f"{estimator} pair order drifted at {atom.family_i}|{atom.family_j}.")
        cached = (
            atom.mi_joint,
            atom.redundancy,
            atom.unique_i,
            atom.unique_j,
            atom.synergy,
        )
        for name, value, printed in zip(("I", "R", "U_i", "U_j", "S"), cached, row[2:], strict=True):
            gap = abs(value - printed)
            worst = max(worst, gap)
            if gap > _TABLE_TOLERANCE_BITS:
                raise ValueError(
                    f"{estimator} {atom.family_i}|{atom.family_j} {name}: "
                    f"cache {value:.6f} vs Table S2 {printed:.3f} (gap {gap:.6f})."
                )
        total = atom.redundancy + atom.unique_i + atom.unique_j + atom.synergy
        if abs(total - atom.mi_joint) > 1e-6:
            raise ValueError(
                f"{estimator} {atom.family_i}|{atom.family_j} breaks "
                f"I = R + U_i + U_j + S by {abs(total - atom.mi_joint):.3e}."
            )
        # Touch the collapse check so a pair with two positive uniques fails here.
        _ = atom.collapsed_side
    logger.info(
        "Table S2 Panel A %s: max |cache - printed| = %.6f bits",
        estimator,
        worst,
    )


def _bit_span(values: Iterable[float]) -> str:
    """Format a thousandths range with the Figure 4 en dash, low to high."""
    rounded = [float(f"{float(value):.3f}") for value in values]
    return f"{min(rounded):.3f}\u2013{max(rounded):.3f}"


def _pair_label(atom: PairAtoms) -> str:
    return f"{_PAIR_ABBREV[atom.family_i]}\u2013{_PAIR_ABBREV[atom.family_j]}"


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
