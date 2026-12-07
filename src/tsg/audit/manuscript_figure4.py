"""Manuscript Figure 4: BROJA PID and regularized Gaussian O-information.

Panels follow Section 4.2. Values are read from the cached N=1500 / SNR=20 dB
tables; this module does not re-estimate PID or resample :math:`\\Omega`.
Regime names come from :mod:`tsg.audit.publication_labels`. Family colors on
the one-versus-rest axis are the Fig. S7 palette in
:data:`tsg.audit.plotting.FAMILY_COLORS`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    FAMILY_PUBLICATION_ORDER,
    REGIME_PUBLICATION_ORDER,
    family_label,
    regime_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_MUTED = "#4a4a4a"
_FONT = "DejaVu Sans"
_HOLM_ALPHA = 0.05
_ATOM_NOISE = 1e-8

# Atom hues stay off the Fig. S7 family palette (blue, orange, green, purple)
# so a family-colored tick cannot be read as an atom.
_ATOM_COLORS = {
    "redundancy": "#8C6A3D",
    "unique_i": "#1F7A8C",
    "unique_j": "#355070",
    "synergy": "#C7302B",
}
_ATOM_LABELS = (
    ("redundancy", r"Redundancy $R$"),
    ("unique_i", r"Unique $U_i$"),
    ("unique_j", r"Unique $U_j$"),
    ("synergy", r"Synergy $S$"),
)

# Display order of the pairwise atoms. Abbreviations are the Table 2 names
# shortened only where a full pair will not fit a facet tick; panel (b)
# prints the full family names.
_PAIR_ABBREV = {
    "visibility": "Vis.",
    "proximity": "Prox.",
    "transition": "Trans.",
    "similarity": "Sim.",
}
_SCOPE_ORDER = (
    "global",
    "stochastic",
    "chaotic_flows",
    "discrete_maps",
    "structured_other",
)
_SCOPE_LABELS = {
    "global": "Global",
    "stochastic": "Stochastic",
    "chaotic_flows": "Chaotic flows",
    "discrete_maps": "Discrete maps",
    "structured_other": "Structured/\nnonstationary",
}
_GROUP_LABELS = {
    "stochastic": "Stochastic",
    "chaotic_flows": "Chaotic flows",
    "discrete_maps": "Discrete maps",
    "structured_other": "Structured/nonstationary",
}
_HEADLINE_OMEGA = frozenset({"Global", "Stochastic", "Antipersistent fBm"})


@dataclass(frozen=True)
class Figure4Style:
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
    height_in: float = 7.35
    pad_inches: float = 0.06
    dpi: int = 300


@dataclass(frozen=True)
class Figure4Data:
    """Cached RQ2 tables behind Figure 4."""

    pid: pd.DataFrame
    one_vs_rest: pd.DataFrame
    omega: pd.DataFrame


@dataclass(frozen=True)
class OmegaDisplayRow:
    """One horizontal interval in panel (c)."""

    label: str
    omega_bits: float
    ci_low: float
    ci_high: float
    p_holm: float
    callout: str | None

    @property
    def significant(self) -> bool:
        """Holm–Bonferroni permutation test at :data:`_HOLM_ALPHA`."""
        return bool(np.isfinite(self.p_holm) and self.p_holm < _HOLM_ALPHA)


def default_tables_dir() -> Path:
    """Return the N=1500 / SNR=20 dB paper-bundle table directory."""
    return (
        Path(__file__).resolve().parents[3]
        / "outputs"
        / "n1500_snr20_bundle"
        / "paper_bundle"
        / "tables"
    )


def load_figure4_data(tables_dir: Path | None = None) -> Figure4Data:
    """Load the cached BROJA, one-versus-rest, and bootstrap-:math:`\\Omega` tables.

    Parameters
    ----------
    tables_dir
        Directory that holds ``b1_pid_broja.csv``, ``b1_pid_one_vs_rest.csv``,
        and ``b1_o_information_bootstrap.csv``. Defaults to the evaluation-cell
        bundle.

    Returns
    -------
    Figure4Data
        Three frames, unchanged from disk.
    """
    root = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    pid_path = root / "b1_pid_broja.csv"
    rest_path = root / "b1_pid_one_vs_rest.csv"
    omega_path = root / "b1_o_information_bootstrap.csv"
    for path in (pid_path, rest_path, omega_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing cached RQ2 table: {path}")
    pid = pd.read_csv(pid_path)
    rest = pd.read_csv(rest_path)
    omega = pd.read_csv(omega_path)
    _require_columns(
        pid,
        (
            "scope",
            "group",
            "family_i",
            "family_j",
            "estimator",
            "redundancy",
            "unique_i",
            "unique_j",
            "synergy",
            "mi_joint",
        ),
        pid_path,
    )
    _require_columns(
        rest,
        (
            "family",
            "estimator",
            "redundancy",
            "unique_family",
            "unique_rest",
            "synergy",
        ),
        rest_path,
    )
    _require_columns(
        omega,
        ("scope", "group", "omega_bits", "ci_low", "ci_high", "p_holm", "n_bootstrap"),
        omega_path,
    )
    logger.info("Loaded Figure 4 tables from %s", root)
    return Figure4Data(pid=pid, one_vs_rest=rest, omega=omega)


def pairwise_scope_frame(frame: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Return the six BROJA pairs of ``scope`` in publication order.

    Parameters
    ----------
    frame
        ``b1_pid_broja.csv`` as a data frame.
    scope
        ``global`` or a dynamic-macro-group id.

    Returns
    -------
    pandas.DataFrame
        Six rows. Solver noise below :data:`_ATOM_NOISE` is not clipped here.
    """
    if scope == "global":
        sub = frame[frame["scope"].astype(str) == "global"]
    else:
        sub = frame[
            (frame["scope"].astype(str) == "group") & (frame["group"].astype(str) == scope)
        ]
    rows: list[pd.Series] = []
    for left, right in combinations(FAMILY_PUBLICATION_ORDER, 2):
        match = sub[
            (sub["family_i"].astype(str) == left) & (sub["family_j"].astype(str) == right)
        ]
        if len(match) != 1:
            raise ValueError(
                f"Expected one BROJA pair for {scope} {left}|{right}, found {len(match)}."
            )
        rows.append(match.iloc[0])
    return pd.DataFrame(rows)


def facet_callout(scope: str, pairs: pd.DataFrame) -> str | None:
    """Return the Section 4.2 annotation for a macro-group facet.

    Chaotic flows quote the largest synergy atom in bits. Structured
    dynamics are marked as the ``n=40`` null floor rather than as a
    synergy percentage.
    """
    if scope == "chaotic_flows":
        row = pairs.loc[pairs["synergy"].astype(float).idxmax()]
        pair = _pair_tick(str(row["family_i"]), str(row["family_j"])).replace("\n", "–")
        return f"{pair}\n{float(row['synergy']):.3f} of {float(row['mi_joint']):.3f}"
    if scope == "structured_other":
        return r"$n=40$ (at null)"
    return None


def omega_display_rows(frame: pd.DataFrame) -> list[OmegaDisplayRow]:
    """Order :math:`\\Omega` from the global panel through Table 1 regimes.

    Callouts are attached only to the three scopes quoted in Section 4.2
    (global, stochastic, antipersistent fBm). Significance is
    ``p_holm < 0.05`` and is independent of the callout.
    """
    rows: list[OmegaDisplayRow] = []
    global_match = frame[frame["scope"].astype(str) == "global"]
    if len(global_match) != 1:
        raise ValueError(f"Expected one global Ω row, found {len(global_match)}.")
    rows.append(_omega_row("Global", global_match.iloc[0]))
    for group in _SCOPE_ORDER[1:]:
        match = frame[
            (frame["scope"].astype(str) == "group") & (frame["group"].astype(str) == group)
        ]
        if len(match) != 1:
            raise ValueError(f"Expected one Ω row for {group}, found {len(match)}.")
        rows.append(_omega_row(_GROUP_LABELS[group], match.iloc[0]))
    for regime in REGIME_PUBLICATION_ORDER:
        match = frame[
            (frame["scope"].astype(str) == "regime")
            & (frame["group"].astype(str) == regime)
        ]
        if len(match) != 1:
            raise ValueError(f"Expected one Ω row for {regime}, found {len(match)}.")
        rows.append(_omega_row(regime_label(regime), match.iloc[0]))
    return rows


def one_vs_rest_broja(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the four BROJA one-versus-rest rows in publication order."""
    broja = frame[frame["estimator"].astype(str) == "broja"]
    rows: list[pd.Series] = []
    for family in FAMILY_PUBLICATION_ORDER:
        match = broja[broja["family"].astype(str) == family]
        if len(match) != 1:
            raise ValueError(
                f"Expected one BROJA one-versus-rest row for {family}, found {len(match)}."
            )
        rows.append(match.iloc[0])
    return pd.DataFrame(rows)


def unique_information_range(rest: pd.DataFrame) -> str:
    """Format the Section 4.2 unique-information interval, e.g. ``0.526–0.596``."""
    rounded = [float(f"{float(value):.3f}") for value in rest["unique_family"].tolist()]
    return f"{min(rounded):.3f}–{max(rounded):.3f}"


class InformationComplementarityFigure:
    """Three-panel Figure 4 for the informational-complementarity results."""

    def __init__(
        self,
        data: Figure4Data | None = None,
        style: Figure4Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure4_data()
        self.style = style or Figure4Style()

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
        outer = fig.add_gridspec(
            2,
            1,
            height_ratios=[1.02, 1.48],
            hspace=0.58,
            left=0.10,
            right=0.988,
            top=0.905,
            bottom=0.072,
        )
        facets = outer[0].subgridspec(1, 5, wspace=0.18)
        lower = outer[1].subgridspec(1, 2, wspace=0.42, width_ratios=[1.0, 1.62])
        axes_a = [fig.add_subplot(facets[0, index]) for index in range(5)]
        ax_b = fig.add_subplot(lower[0, 0])
        ax_c = fig.add_subplot(lower[0, 1])
        self._draw_pairwise(axes_a)
        self._draw_one_vs_rest(ax_b)
        self._draw_omega(fig, ax_c)
        self._atom_legend(fig)
        self._panel_letter(axes_a[0], "(a)")
        self._panel_letter(ax_b, "(b)")
        self._panel_letter(ax_c, "(c)")
        logger.info(
            "Built Figure 4 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_4.pdf``.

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

    def _draw_pairwise(self, axes: list[plt.Axes]) -> None:
        prepared: list[tuple[str, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        tallest = 0.0
        for scope in _SCOPE_ORDER:
            pairs = pairwise_scope_frame(self.data.pid, scope)
            redundancy = _nonnegative(pairs["redundancy"])
            unique_i = _nonnegative(pairs["unique_i"])
            unique_j = _nonnegative(pairs["unique_j"])
            synergy = _nonnegative(pairs["synergy"])
            tallest = max(tallest, float(np.max(redundancy + unique_i + unique_j + synergy)))
            prepared.append((scope, pairs, redundancy, unique_i, unique_j, synergy))
        # One bit scale across facets so a short, synergy-dominated bar
        # stays short next to the global decomposition.
        ymax = tallest / 0.90
        pair_labels = [
            _pair_tick(left, right).replace("\n", "–")
            for left, right in combinations(FAMILY_PUBLICATION_ORDER, 2)
        ]
        for ax, (scope, pairs, redundancy, unique_i, unique_j, synergy) in zip(axes, prepared):
            x = np.arange(len(pairs), dtype=float)
            ax.bar(x, redundancy, width=0.78, color=_ATOM_COLORS["redundancy"], zorder=3)
            ax.bar(
                x,
                unique_i,
                width=0.78,
                bottom=redundancy,
                color=_ATOM_COLORS["unique_i"],
                zorder=3,
            )
            ax.bar(
                x,
                unique_j,
                width=0.78,
                bottom=redundancy + unique_i,
                color=_ATOM_COLORS["unique_j"],
                zorder=3,
            )
            ax.bar(
                x,
                synergy,
                width=0.78,
                bottom=redundancy + unique_i + unique_j,
                color=_ATOM_COLORS["synergy"],
                zorder=3,
            )
            ax.set_xticks(x)
            ax.set_xticklabels(
                pair_labels,
                fontsize=5.5,
                rotation=90,
                rotation_mode="anchor",
                ha="right",
                va="center",
                color=_INK,
            )
            ax.tick_params(axis="x", pad=2, length=2.2, width=0.5, color=_INK)
            _reveal_ticklabels(ax, axis="x")
            ax.set_xlim(-0.55, len(pairs) - 0.45)
            ax.set_ylim(0.0, ymax)
            ax.yaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.axhline(0.0, color=_INK, linewidth=0.5, zorder=2)
            self._despine(ax)
            ax.tick_params(axis="y", labelsize=6, length=2.5, width=0.5, colors=_INK)
            title = _SCOPE_LABELS[scope]
            ax.set_title(
                title,
                fontsize=6.3 if "\n" in title else 7.0,
                fontweight="bold",
                color=_INK,
                pad=2,
            )
            callout = facet_callout(scope, pairs)
            if callout is not None:
                ax.text(
                    0.04,
                    0.97,
                    callout,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=5.4,
                    color=_INK if scope == "structured_other" else _ATOM_COLORS["synergy"],
                    fontweight="bold",
                    zorder=4,
                )
        axes[0].set_ylabel("Information (bits)", fontsize=7.5, color=_INK, labelpad=6)
        for ax in axes[1:]:
            ax.tick_params(axis="y", labelleft=False)

    def _draw_one_vs_rest(self, ax: plt.Axes) -> None:
        rest = one_vs_rest_broja(self.data.one_vs_rest)
        redundancy = _nonnegative(rest["redundancy"])
        unique_i = _nonnegative(rest["unique_family"])
        unique_j = _nonnegative(rest["unique_rest"])
        synergy = _nonnegative(rest["synergy"])
        x = np.arange(len(rest), dtype=float)
        width = 0.18
        series = (
            (redundancy, "redundancy"),
            (unique_i, "unique_i"),
            (unique_j, "unique_j"),
            (synergy, "synergy"),
        )
        for index, (values, key) in enumerate(series):
            offset = (index - 1.5) * width
            ax.bar(
                x + offset,
                values,
                width=width * 0.92,
                color=_ATOM_COLORS[key],
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [family_label(family) for family in FAMILY_PUBLICATION_ORDER],
            rotation=32,
            rotation_mode="anchor",
            ha="right",
            va="top",
            fontsize=6.4,
        )
        for tick, family in zip(ax.get_xticklabels(), FAMILY_PUBLICATION_ORDER):
            tick.set_color(FAMILY_COLORS[family])
        ax.tick_params(axis="x", length=0, pad=2)
        _reveal_ticklabels(ax, axis="x")
        ceiling = float(np.max(np.stack([redundancy, unique_i, unique_j, synergy])))
        number_y = ceiling + 0.06
        for xpos, value, family in zip(x, unique_i, FAMILY_PUBLICATION_ORDER):
            ax.text(
                xpos,
                number_y,
                f"{float(value):.3f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=FAMILY_COLORS[family],
                zorder=4,
            )
        span = unique_information_range(rest)
        ax.text(
            0.98,
            0.98,
            f"Unique $U_i$: {span} bits",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.4,
            color=_INK,
            zorder=4,
        )
        ax.set_xlim(-0.55, len(rest) - 0.45)
        ax.set_ylim(0.0, number_y + 0.28)
        ax.set_ylabel("Information (bits)", fontsize=7.5, color=_INK, labelpad=6)
        ax.set_xlabel(
            r"$U_i$: family,   $U_j$: complement $X_{-i}$",
            fontsize=6.4,
            color=_INK,
            labelpad=2,
        )
        ax.yaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=_INK, linewidth=0.5, zorder=2)
        self._despine(ax)
        ax.tick_params(axis="y", labelsize=6.5, length=2.5, width=0.5, colors=_INK)

    def _draw_omega(self, fig: plt.Figure, ax: plt.Axes) -> None:
        rows = omega_display_rows(self.data.omega)
        n_bootstrap = int(self.data.omega["n_bootstrap"].iloc[0])
        if int(self.data.omega["n_bootstrap"].nunique()) != 1:
            raise ValueError("Ω bootstrap count is not constant across scopes.")
        ys = _omega_y_positions(len(rows))
        omega = np.array([row.omega_bits for row in rows], dtype=float)
        low = np.array([row.ci_low for row in rows], dtype=float)
        high = np.array([row.ci_high for row in rows], dtype=float)
        y = np.array(ys, dtype=float)
        ax.errorbar(
            omega,
            y,
            xerr=np.vstack([omega - low, high - omega]),
            fmt="o",
            color=_INK,
            ecolor=_INK,
            elinewidth=0.8,
            capsize=2.0,
            markersize=3.4,
            markerfacecolor=_INK,
            markeredgecolor=_INK,
            linestyle="None",
            zorder=3,
        )
        ax.axvline(0.0, color=_INK, linewidth=0.7, zorder=1)
        data_low = float(np.min(low))
        data_high = float(np.max(high))
        ax.set_xlim(data_low - 0.2, data_high + 0.55)
        star_x = [row.ci_high + 0.07 for row in rows if row.significant]
        star_y = [y_pos for row, y_pos in zip(rows, ys) if row.significant]
        if star_x:
            ax.plot(
                star_x,
                star_y,
                linestyle="None",
                marker="*",
                color=_INK,
                markersize=6.2,
                zorder=4,
            )
        callout_artists: list[plt.Text] = []
        for row, y_pos in zip(rows, ys):
            if row.callout is None:
                continue
            if row.ci_low > 0.85:
                artist = ax.text(
                    row.ci_low - 0.06,
                    y_pos,
                    row.callout,
                    ha="right",
                    va="center",
                    fontsize=6.0,
                    color=_INK,
                    fontweight="bold",
                    zorder=4,
                )
            else:
                x_text = row.ci_high + (0.16 if row.significant else 0.06)
                artist = ax.text(
                    x_text,
                    y_pos,
                    row.callout,
                    ha="left",
                    va="center",
                    fontsize=6.0,
                    color=_INK,
                    fontweight="bold",
                    zorder=4,
                )
            callout_artists.append(artist)
        ax.set_yticks(y, [row.label for row in rows])
        for tick in ax.get_yticklabels():
            tick.set_fontsize(6.0)
            tick.set_color(_INK)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", labelsize=6.5, length=2.5, width=0.5, colors=_INK)
        ax.set_xlabel(r"$\Omega$ (bits)", fontsize=7.5, color=_INK)
        ax.xaxis.grid(True, linestyle=":", color="#d5d5d5", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)
        header = max(ys) + 1.55
        ax.set_ylim(min(ys) - 0.65, header + 0.85)
        side_labels = [
            ax.text(
                -0.06,
                header,
                "Synergy-dominated\n" + r"($\Omega<0$)",
                ha="right",
                va="center",
                fontsize=5.8,
                color=_MUTED,
                linespacing=1.05,
                zorder=4,
                clip_on=False,
            ),
            ax.text(
                0.06,
                header,
                "Redundancy-dominated\n" + r"($\Omega>0$)",
                ha="left",
                va="center",
                fontsize=5.8,
                color=_MUTED,
                linespacing=1.05,
                zorder=4,
                clip_on=False,
            ),
        ]
        _fit_zero_flanking_labels(fig, ax, side_labels[0], side_labels[1])
        _expand_xlim_to_fit(fig, ax, callout_artists)
        lo, hi = ax.get_xlim()
        ax.set_xticks([tick for tick in ax.get_xticks() if lo < tick < hi])
        _reveal_ticklabels(ax, axis="x")
        handles = [
            Line2D(
                [0],
                [0],
                color=_INK,
                marker="o",
                markersize=3.4,
                linewidth=0.8,
                label=f"95% bootstrap CI (B={n_bootstrap})",
            ),
            Line2D(
                [0],
                [0],
                color=_INK,
                marker="*",
                linestyle="None",
                markersize=6.2,
                label=r"$p_{\mathrm{holm}}<0.05$",
            ),
        ]
        legend = ax.legend(
            handles=handles,
            loc="lower right",
            frameon=False,
            fontsize=5.8,
            borderaxespad=0.2,
            handletextpad=0.4,
            labelcolor=_INK,
        )
        legend.set_zorder(5)

    def _atom_legend(self, fig: plt.Figure) -> None:
        handles = [
            Patch(facecolor=_ATOM_COLORS[key], edgecolor="none", label=label)
            for key, label in _ATOM_LABELS
        ]
        legend = fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.995),
            ncol=4,
            frameon=False,
            fontsize=7.0,
            handlelength=1.1,
            handleheight=0.7,
            columnspacing=1.1,
            borderaxespad=0.0,
        )
        for text in legend.get_texts():
            text.set_color(_INK)
        fig.text(
            0.52,
            0.958,
            "Vis. = Visibility    Prox. = Proximity    Trans. = Transition    Sim. = Similarity",
            ha="center",
            va="top",
            fontsize=6.2,
            color=_MUTED,
        )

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


def _omega_row(label: str, series: pd.Series) -> OmegaDisplayRow:
    omega = float(series["omega_bits"])
    callout = f"{omega:+.3f}" if label in _HEADLINE_OMEGA else None
    return OmegaDisplayRow(
        label=label,
        omega_bits=omega,
        ci_low=float(series["ci_low"]),
        ci_high=float(series["ci_high"]),
        p_holm=float(series["p_holm"]),
        callout=callout,
    )


def _omega_y_positions(n_rows: int) -> list[float]:
    """Place global, then the four macro-groups, then the twelve regimes.

    A gap separates the three scope blocks named in the Figure 4 caption.
    """
    if n_rows != 17:
        raise ValueError(f"Expected 17 Ω rows (1 + 4 + 12), found {n_rows}.")
    positions: list[float] = []
    cursor = 0.0
    for index in range(n_rows):
        positions.append(cursor)
        cursor -= 1.0
        if index in {0, 4}:
            cursor -= 0.72
    return positions


def _reveal_ticklabels(ax: plt.Axes, *, axis: str) -> None:
    """Keep tick text that hangs outside the spines fully drawn.

    Matplotlib clips tick labels to the axes patch. Vertical and rotated
    labels then lose the half that sits below the spine.
    """
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for label in labels:
        label.set_clip_on(False)


def _pair_tick(left: str, right: str) -> str:
    return f"{_PAIR_ABBREV[left]}\n{_PAIR_ABBREV[right]}"


def _nonnegative(values: pd.Series) -> np.ndarray:
    array = values.to_numpy(dtype=float)
    return np.where(np.isfinite(array) & (array > _ATOM_NOISE), array, 0.0)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")


def _fit_zero_flanking_labels(
    fig: plt.Figure,
    ax: plt.Axes,
    left_text: plt.Text,
    right_text: plt.Text,
    *,
    gap_px: float = 8.0,
) -> None:
    """Widen the limits so the two Ω=0 labels sit fully on opposite sides."""
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer)
        left, right = ax.get_xlim()
        span = right - left
        if span <= 0.0 or ax_box.width <= 0.0:
            return
        pixels_per_data = ax_box.width / span
        zero_px = float(ax.transData.transform((0.0, 0.0))[0])
        left_box = left_text.get_window_extent(renderer)
        right_box = right_text.get_window_extent(renderer)
        new_left = left
        new_right = right
        if left_box.x1 > zero_px - gap_px:
            new_left -= (left_box.x1 - (zero_px - gap_px)) / pixels_per_data
        if left_box.x0 < ax_box.x0 + 2.0:
            new_left -= (ax_box.x0 + 2.0 - left_box.x0) / pixels_per_data
        if right_box.x0 < zero_px + gap_px:
            new_right += (zero_px + gap_px - right_box.x0) / pixels_per_data
        if right_box.x1 > ax_box.x1 - 2.0:
            new_right += (right_box.x1 - (ax_box.x1 - 2.0)) / pixels_per_data
        if abs(new_left - left) < 1e-4 and abs(new_right - right) < 1e-4:
            return
        ax.set_xlim(new_left, new_right)


def _expand_xlim_to_fit(
    fig: plt.Figure,
    ax: plt.Axes,
    texts: list[plt.Text],
    *,
    pad_px: float = 3.0,
) -> None:
    """Widen the x-limits until every listed text sits inside the axes."""
    if not texts:
        return
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer)
        left, right = ax.get_xlim()
        span = right - left
        if span <= 0.0 or ax_box.width <= 0.0:
            return
        new_left = left
        new_right = right
        for text in texts:
            box = text.get_window_extent(renderer)
            if box.x0 < ax_box.x0 + pad_px:
                new_left -= span * (ax_box.x0 + pad_px - box.x0) / ax_box.width
            if box.x1 > ax_box.x1 - pad_px:
                new_right += span * (box.x1 - (ax_box.x1 - pad_px)) / ax_box.width
        if abs(new_left - left) < 1e-4 and abs(new_right - right) < 1e-4:
            return
        ax.set_xlim(new_left, new_right)
