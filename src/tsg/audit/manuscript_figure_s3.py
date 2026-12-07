"""Supplementary Figure S3, second critical-frontier companion to Figure 3(a).

Panel (a) aligns the primary-cell family confusion of Figure S8 with the
clean-panel Silhouette that Figure S2(a) and Figure 3(a) already use.
Panel (b) is the logistic-versus-random-forest gap on the isolated binary
probes behind Table 4, Panel B. Figure 3(a) already shows Silhouette against
Random Forest Macro-F1 and the Random Forest family-minus-full gap, so those
two displays are not repeated.

Numbers are read from the cached primary-cell confusion matrices and from
the cached binary-probe table. Graphs and classifiers are not refit.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr

from tsg.audit.manuscript_figure2 import _apply_font, _save_figure
from tsg.audit.manuscript_figure3 import (
    _FAMILY_COLUMNS,
    _PAIR_MARKERS,
    _PAIRS,
    _text_on_rgba,
    load_figure3_data,
    published_f1,
)
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import family_label, pair_axis_label

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_GRID = "#d5d5d5"
_HEADER_COLOR: dict[str, str] = {
    "visibility": "#1a4a78",
    "proximity": "#1c6b30",
    "transition": "#b35a00",
    "similarity": "#6b3860",
}
_PRIMARY_METRICS = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/metrics.json"
)
_BINARY = Path(
    "outputs/n1500_snr20_bundle/paper_bundle/tables/"
    "b3_hard_critical_pairs_binary_hard.csv"
)

# Table 4, Panel B, primary cell, three decimals: RF F1, RF AUROC, LR F1.
# Column order in the printed table is not the family order used on the axes.
TABLE4_PANEL_B: dict[tuple[str, str], tuple[float, float, float]] = {
    ("arma_correlated__lorenz", "visibility"): (0.921, 0.981, 0.896),
    ("arma_correlated__lorenz", "transition"): (0.887, 0.965, 0.661),
    ("arma_correlated__lorenz", "proximity"): (0.921, 0.968, 0.921),
    ("arma_correlated__lorenz", "similarity"): (0.975, 0.998, 0.975),
    ("arma_correlated__lorenz", "full"): (0.947, 0.995, 0.949),
    ("lorenz__rossler", "visibility"): (1.000, 1.000, 1.000),
    ("lorenz__rossler", "transition"): (1.000, 1.000, 0.975),
    ("lorenz__rossler", "proximity"): (1.000, 1.000, 1.000),
    ("lorenz__rossler", "similarity"): (0.975, 0.998, 0.975),
    ("lorenz__rossler", "full"): (1.000, 1.000, 1.000),
    ("fbm_persistent__brownian", "visibility"): (0.818, 0.899, 0.871),
    ("fbm_persistent__brownian", "transition"): (0.765, 0.838, 0.773),
    ("fbm_persistent__brownian", "proximity"): (0.834, 0.935, 0.870),
    ("fbm_persistent__brownian", "similarity"): (0.656, 0.786, 0.790),
    ("fbm_persistent__brownian", "full"): (0.793, 0.896, 0.818),
    ("logistic_weak__logistic", "visibility"): (1.000, 1.000, 1.000),
    ("logistic_weak__logistic", "transition"): (1.000, 1.000, 1.000),
    ("logistic_weak__logistic", "proximity"): (1.000, 1.000, 1.000),
    ("logistic_weak__logistic", "similarity"): (1.000, 1.000, 1.000),
    ("logistic_weak__logistic", "full"): (1.000, 1.000, 1.000),
    ("regime_switching__quasiperiodic", "visibility"): (1.000, 1.000, 0.975),
    ("regime_switching__quasiperiodic", "transition"): (0.714, 0.834, 0.713),
    ("regime_switching__quasiperiodic", "proximity"): (0.896, 0.958, 0.900),
    ("regime_switching__quasiperiodic", "similarity"): (0.770, 0.901, 0.817),
    ("regime_switching__quasiperiodic", "full"): (0.950, 0.998, 0.897),
}

# LR AUROC is the unpublished column of the same binary cache. Three decimals.
_LR_AUROC: dict[tuple[str, str], float] = {
    ("arma_correlated__lorenz", "visibility"): 0.960,
    ("arma_correlated__lorenz", "transition"): 0.698,
    ("arma_correlated__lorenz", "proximity"): 0.990,
    ("arma_correlated__lorenz", "similarity"): 0.978,
    ("arma_correlated__lorenz", "full"): 0.995,
    ("lorenz__rossler", "visibility"): 1.000,
    ("lorenz__rossler", "transition"): 1.000,
    ("lorenz__rossler", "proximity"): 1.000,
    ("lorenz__rossler", "similarity"): 0.998,
    ("lorenz__rossler", "full"): 1.000,
    ("fbm_persistent__brownian", "visibility"): 0.922,
    ("fbm_persistent__brownian", "transition"): 0.828,
    ("fbm_persistent__brownian", "proximity"): 0.920,
    ("fbm_persistent__brownian", "similarity"): 0.860,
    ("fbm_persistent__brownian", "full"): 0.920,
    ("logistic_weak__logistic", "visibility"): 1.000,
    ("logistic_weak__logistic", "transition"): 1.000,
    ("logistic_weak__logistic", "proximity"): 1.000,
    ("logistic_weak__logistic", "similarity"): 1.000,
    ("logistic_weak__logistic", "full"): 1.000,
    ("regime_switching__quasiperiodic", "visibility"): 1.000,
    ("regime_switching__quasiperiodic", "transition"): 0.848,
    ("regime_switching__quasiperiodic", "proximity"): 0.955,
    ("regime_switching__quasiperiodic", "similarity"): 0.850,
    ("regime_switching__quasiperiodic", "full"): 0.978,
}


@dataclass(frozen=True)
class FigureS3Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the class text width
        (468.33 pt), so a font size set here is the size printed by
        ``\\includegraphics[width=\\textwidth]``.
    pad_inches
        Outer padding passed to ``savefig``.
    dpi
        Raster fallback. Marks, heatmap cells, and text stay vector.
    """

    width_in: float = 6.50
    height_in: float = 5.02
    pad_inches: float = 0.06
    dpi: int = 300


@dataclass(frozen=True)
class _ConfusionPoint:
    pair: str
    view: str
    silhouette: float
    fisher_ratio: float
    confusion_rate: float
    recall_a_to_b: float
    recall_b_to_a: float


@dataclass(frozen=True)
class _ProbeDelta:
    pair: str
    view: str
    f1_rf: float
    f1_lr: float
    auroc_rf: float
    auroc_lr: float
    delta_f1: float
    delta_auroc: float


@dataclass(frozen=True)
class AlignmentStats:
    """Spearman alignment of clean geometry and primary-cell confusion.

    Attributes
    ----------
    n_points
        Family--pair points. The full matrix is excluded.
    silhouette_rho, silhouette_p
        Rank correlation of pairwise Silhouette and the mutual confusion rate.
    fisher_rho, fisher_p
        Same points, with the clean-panel Fisher ratio in place of Silhouette.
    """

    n_points: int
    silhouette_rho: float
    silhouette_p: float
    fisher_rho: float
    fisher_p: float


@dataclass(frozen=True)
class FigureS3Data:
    """Cached inputs for supplementary Figure S3.

    Attributes
    ----------
    confusion
        One row per critical pair and descriptor view, including ``full``.
        Confusion is the 12-class Random Forest at the primary cell.
    probes
        Published binary-probe scores and signed LR minus RF gaps.
    alignment
        Spearman statistics on the 20 family--pair confusion points.
    """

    confusion: tuple[_ConfusionPoint, ...]
    probes: tuple[_ProbeDelta, ...]
    alignment: AlignmentStats


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _view_color(view: str) -> str:
    if view == "full":
        return _FULL
    return FAMILY_COLORS[view]


def _format_delta(value: float) -> str:
    if abs(value) < 5e-4:
        return "0.000"
    return f"{value:+.3f}"


def _pair_legend(pair_id: str) -> str:
    return {
        "arma_correlated__lorenz": "ARMA–Lorenz",
        "lorenz__rossler": "Lorenz–Rössler",
        "fbm_persistent__brownian": "fBm–Brownian",
        "logistic_weak__logistic": "Weak–full logistic",
        "regime_switching__quasiperiodic": "Switching–quasiperiodic",
    }[pair_id]


def _published_delta(left: float, right: float) -> float:
    """Return ``published(left) - published(right)`` at three decimals."""
    return round(published_f1(left) - published_f1(right), 3)


def confusion_alignment(points: tuple[_ConfusionPoint, ...]) -> AlignmentStats:
    """Spearman correlation on the 20 family--pair points, Full excluded.

    Parameters
    ----------
    points
        Clean geometry and primary-cell Random Forest confusion, one row per
        critical pair and view.

    Returns
    -------
    AlignmentStats
        Silhouette and Fisher correlations against the mutual confusion rate.

    Raises
    ------
    ValueError
        If the family subset is not the 20-point sample used by Figure 3(a).
    """
    family = [point for point in points if point.view in _FAMILY_COLUMNS]
    if len(family) != len(_PAIRS) * len(_FAMILY_COLUMNS):
        raise ValueError(f"Expected 20 family--pair points, found {len(family)}")
    silhouette = [point.silhouette for point in family]
    fisher = [point.fisher_ratio for point in family]
    confusion = [point.confusion_rate for point in family]
    sil = spearmanr(silhouette, confusion)
    fish = spearmanr(fisher, confusion)
    return AlignmentStats(
        n_points=len(family),
        silhouette_rho=float(sil.statistic),
        silhouette_p=float(sil.pvalue),
        fisher_rho=float(fish.statistic),
        fisher_p=float(fish.pvalue),
    )


def _load_confusion(root: Path, geometry: dict[tuple[str, str], tuple[float, float]]) -> tuple[_ConfusionPoint, ...]:
    """Read 12-class Random Forest confusion from the primary-cell cache."""
    path = root / _PRIMARY_METRICS
    if not path.is_file():
        raise FileNotFoundError(
            f"Primary-cell metrics are not cached at {path}. "
            "Figure S3 does not refit classifiers."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload["config"]
    if int(config["n_steps"]) != 1500 or int(config["n_realizations"]) != 20:
        raise ValueError(
            "Confusion cache is not the N=1500, R=20 primary cell "
            f"(N={config.get('n_steps')}, R={config.get('n_realizations')})"
        )
    matrices: dict[str, pd.DataFrame] = {}
    for view_payload in payload["classification"]["views"]:
        if view_payload["model"] != "random_forest":
            continue
        matrix = pd.DataFrame.from_dict(
            view_payload["confusion_normalized"],
            orient="index",
        ).astype(float)
        row_sums = matrix.to_numpy(dtype=float).sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError(f"{view_payload['view']} confusion rows do not sum to 1")
        matrices[str(view_payload["view"])] = matrix
    details = payload["classification"]["critical_pair_details"]
    full = matrices["full"]
    # Section 4.1 anchor: symmetric 20% mutual confusion on the full matrix.
    anchored = 0.5 * (
        float(full.loc["brownian", "fbm_persistent"])
        + float(full.loc["fbm_persistent", "brownian"])
    )
    if abs(anchored - 0.20) > 1e-8:
        raise ValueError(
            f"Full-matrix fBm–Brownian confusion is {anchored:.4f}, expected 0.20"
        )
    points: list[_ConfusionPoint] = []
    views = (*_FAMILY_COLUMNS, "full")
    for pair in _PAIRS:
        left, right = pair.split("__", 1)
        for view in views:
            matrix = matrices[view]
            recall_ab = float(matrix.loc[left, right])
            recall_ba = float(matrix.loc[right, left])
            rate = 0.5 * (recall_ab + recall_ba)
            cached = float(details[pair][view]["random_forest"]["confusion_rate"])
            if abs(rate - cached) > 1e-12:
                raise ValueError(
                    f"Confusion rate for {pair} / {view} disagrees with "
                    f"critical_pair_details ({rate:.6f} vs {cached:.6f})"
                )
            silhouette, fisher = geometry[(pair, view)]
            points.append(
                _ConfusionPoint(
                    pair=pair,
                    view=view,
                    silhouette=silhouette,
                    fisher_ratio=fisher,
                    confusion_rate=rate,
                    recall_a_to_b=recall_ab,
                    recall_b_to_a=recall_ba,
                )
            )
    return tuple(points)


def _load_probes(root: Path) -> tuple[_ProbeDelta, ...]:
    """Read binary F1 and AUROC and check them against Table 4, Panel B."""
    path = root / _BINARY
    if not path.is_file():
        raise FileNotFoundError(
            f"Binary critical-pair table is not cached at {path}. "
            "Figure S3 does not refit classifiers."
        )
    binary = pd.read_csv(path)
    if set(binary["n_steps"].astype(int)) != {1500} or set(binary["snr_db"].astype(float)) != {20.0}:
        raise ValueError("Binary critical-pair table is not the primary cell")
    figure3 = load_figure3_data(root)
    scored = {
        (row.pair, row.view, row.model): float(row.f1)
        for row in figure3.scores
    }
    probes: list[_ProbeDelta] = []
    views = (*_FAMILY_COLUMNS, "full")
    for pair in _PAIRS:
        for view in views:
            rows = {
                model: binary[
                    (binary["pair"] == pair)
                    & (binary["view"] == view)
                    & (binary["model"] == model)
                ]
                for model in ("random_forest", "logistic")
            }
            if any(len(frame) != 1 for frame in rows.values()):
                raise ValueError(f"Expected one binary row for {pair} / {view}")
            rf = rows["random_forest"].iloc[0]
            lr = rows["logistic"].iloc[0]
            if abs(float(rf["f1"]) - scored[(pair, view, "random_forest")]) > 1e-12:
                raise ValueError(f"Binary RF F1 drifted from Figure 3 for {pair} / {view}")
            if abs(float(lr["f1"]) - scored[(pair, view, "logistic")]) > 1e-12:
                raise ValueError(f"Binary LR F1 drifted from Figure 3 for {pair} / {view}")
            f1_rf = published_f1(float(rf["f1"]))
            f1_lr = published_f1(float(lr["f1"]))
            auroc_rf = published_f1(float(rf["auroc"]))
            auroc_lr = published_f1(float(lr["auroc"]))
            expected = TABLE4_PANEL_B[(pair, view)]
            got = (f1_rf, auroc_rf, f1_lr)
            if got != expected:
                raise ValueError(
                    f"Table 4 Panel B mismatch for {pair} / {view}: "
                    f"cache rounds to {got}, table prints {expected}"
                )
            if auroc_lr != _LR_AUROC[(pair, view)]:
                raise ValueError(
                    f"LR AUROC for {pair} / {view} rounds to {auroc_lr:.3f}, "
                    f"expected {_LR_AUROC[(pair, view)]:.3f}"
                )
            probes.append(
                _ProbeDelta(
                    pair=pair,
                    view=view,
                    f1_rf=f1_rf,
                    f1_lr=f1_lr,
                    auroc_rf=auroc_rf,
                    auroc_lr=auroc_lr,
                    delta_f1=_published_delta(f1_lr, f1_rf),
                    delta_auroc=_published_delta(auroc_lr, auroc_rf),
                )
            )
    return tuple(probes)


def load_figure_s3_data(root: Path | None = None) -> FigureS3Data:
    """Load confusion, geometry, and binary probes from the audit caches.

    Parameters
    ----------
    root
        Repository root. Defaults to the tree that contains this module.

    Returns
    -------
    FigureS3Data
        Validated rows. Raises ``ValueError`` when a cache disagrees with
        Table 4, Panel B, or with the full-matrix recalls of Section 4.1.

    Raises
    ------
    FileNotFoundError
        A required cache file is absent. The loader never refits models.
    """
    root = Path(root) if root is not None else _repo_root()
    figure3 = load_figure3_data(root)
    geometry = {
        (row.pair, row.view): (float(row.silhouette), float(row.fisher_ratio))
        for row in figure3.geometry
    }
    confusion = _load_confusion(root, geometry)
    probes = _load_probes(root)
    alignment = confusion_alignment(confusion)
    if alignment.n_points != 20:
        raise ValueError(f"Alignment sample has {alignment.n_points} points")
    if not np.isfinite(alignment.silhouette_rho) or alignment.silhouette_rho >= 0.0:
        raise ValueError(
            "Family confusion should decline with Silhouette; "
            f"got rho={alignment.silhouette_rho:.4f}"
        )
    logger.info(
        "Figure S3 alignment: n=%d silhouette rho=%.4f p=%.4g; fisher rho=%.4f p=%.4g",
        alignment.n_points,
        alignment.silhouette_rho,
        alignment.silhouette_p,
        alignment.fisher_rho,
        alignment.fisher_p,
    )
    return FigureS3Data(confusion=confusion, probes=probes, alignment=alignment)


def _probe(data: FigureS3Data, pair: str, view: str) -> _ProbeDelta:
    for row in data.probes:
        if row.pair == pair and row.view == view:
            return row
    raise KeyError(f"No binary probe for {pair} / {view}")


def _confusion(data: FigureS3Data, pair: str, view: str) -> _ConfusionPoint:
    for row in data.confusion:
        if row.pair == pair and row.view == view:
            return row
    raise KeyError(f"No confusion point for {pair} / {view}")


def _gap_norm(data: FigureS3Data) -> TwoSlopeNorm:
    """One zero-centered scale for both LR−RF heatmaps."""
    family = [row for row in data.probes if row.view in _FAMILY_COLUMNS]
    values = [row.delta_f1 for row in family] + [row.delta_auroc for row in family]
    low = float(min(values))
    high = float(max(values))
    if low >= 0.0 or high <= 0.0:
        raise ValueError(f"LR−RF gaps do not cross zero (min={low}, max={high})")
    return TwoSlopeNorm(vmin=low, vcenter=0.0, vmax=high)


class ManuscriptFigureS3:
    """Two-panel critical-frontier figure for the supplementary results."""

    def __init__(
        self,
        data: FigureS3Data,
        style: FigureS3Style | None = None,
    ) -> None:
        self.data = data
        self.style = style or FigureS3Style()

    def build(self) -> Figure:
        """Return the figure with no global title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        _apply_font()
        style = self.style
        fig = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        scatter = fig.add_axes((0.100, 0.548, 0.860, 0.278))
        f1_axis = fig.add_axes((0.198, 0.064, 0.328, 0.348))
        auroc_axis = fig.add_axes((0.562, 0.064, 0.328, 0.348))
        color_axis = fig.add_axes((0.908, 0.112, 0.015, 0.250))
        norm = _gap_norm(self.data)
        self._draw_scatter(scatter)
        self._draw_heatmap(f1_axis, "delta_f1", norm, label_rows=True)
        self._draw_heatmap(auroc_axis, "delta_auroc", norm, label_rows=False)
        self._add_colorbar(fig, color_axis, norm)
        self._add_legends(fig)
        self._add_panel_letters(fig, scatter, f1_axis)
        logger.info(
            "Built Figure S3 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S3.pdf``.

        Returns
        -------
        pathlib.Path
            ``path`` after a successful write.
        """
        figure = self.build()
        return _save_figure(
            figure,
            path,
            pad_inches=self.style.pad_inches,
            dpi=self.style.dpi,
        )

    def _draw_scatter(self, axis: Axes) -> None:
        """Clean Silhouette against 12-class family mutual confusion."""
        for pair in _PAIRS:
            for view in _FAMILY_COLUMNS:
                point = _confusion(self.data, pair, view)
                axis.scatter(
                    [point.silhouette],
                    [100.0 * point.confusion_rate],
                    s=36,
                    marker=_PAIR_MARKERS[pair],
                    c=_view_color(view),
                    edgecolors="white",
                    linewidths=0.55,
                    zorder=3,
                )
        axis.set_xlim(-0.02, 0.72)
        axis.set_ylim(-2.0, 38.0)
        axis.set_xticks([0.0, 0.2, 0.4, 0.6])
        axis.set_yticks([0, 10, 20, 30])
        axis.set_xlabel(
            "Pairwise Silhouette (clean panel)",
            fontsize=8,
            color=_INK,
            labelpad=3,
        )
        axis.set_ylabel("Mutual confusion rate (%)", fontsize=8, color=_INK)
        axis.tick_params(labelsize=7, colors=_INK, length=3, width=0.5)
        axis.grid(True, lw=0.35, color=_GRID, zorder=0)
        axis.set_axisbelow(True)
        self._style_data_axis(axis)
        rho = self.data.alignment.silhouette_rho
        p_value = self.data.alignment.silhouette_p
        axis.text(
            0.70,
            35.6,
            f"Spearman $\\rho$ = {rho:.2f}\n$p$ = {p_value:.3f}",
            ha="right",
            va="top",
            fontsize=7.2,
            color=_INK,
            zorder=4,
        )

    def _draw_heatmap(
        self,
        axis: Axes,
        field: str,
        norm: TwoSlopeNorm,
        *,
        label_rows: bool,
    ) -> None:
        """Family-column LR minus RF gap. Cells are vector rectangles."""
        cmap = plt.get_cmap("RdBu")
        matrix = np.array(
            [
                [
                    getattr(_probe(self.data, pair, view), field)
                    for view in _FAMILY_COLUMNS
                ]
                for pair in _PAIRS
            ],
            dtype=float,
        )
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = float(matrix[row, column])
                rgba = tuple(cmap(norm(value)))
                axis.add_patch(
                    Rectangle(
                        (column - 0.5, row - 0.5),
                        1.0,
                        1.0,
                        facecolor=rgba,
                        edgecolor="white",
                        linewidth=0.8,
                        zorder=1,
                    )
                )
                axis.text(
                    column,
                    row,
                    _format_delta(value),
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color=_text_on_rgba(rgba),
                    fontweight="bold" if abs(value) >= 0.03 else "regular",
                    zorder=3,
                )
        axis.set_xlim(-0.5, len(_FAMILY_COLUMNS) - 0.5)
        axis.set_ylim(len(_PAIRS) - 0.5, -0.5)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.tick_params(length=0)
        title = (
            r"$\Delta\mathrm{F1}_{\mathrm{LR}-\mathrm{RF}}$"
            if field == "delta_f1"
            else r"$\Delta\mathrm{AUROC}_{\mathrm{LR}-\mathrm{RF}}$"
        )
        axis.set_title(title, fontsize=7.4, color=_INK, pad=16)
        for column, view in enumerate(_FAMILY_COLUMNS):
            axis.annotate(
                family_label(view),
                xy=(column, -0.5),
                xytext=(0, 3.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5.5,
                fontweight="bold",
                color=_HEADER_COLOR[view],
                clip_on=False,
                annotation_clip=False,
                zorder=4,
            )
        if label_rows:
            for row, pair in enumerate(_PAIRS):
                axis.text(
                    -0.04,
                    row,
                    pair_axis_label(pair),
                    ha="right",
                    va="center",
                    fontsize=5.6,
                    color=_INK,
                    linespacing=0.90,
                    clip_on=False,
                    transform=axis.get_yaxis_transform(),
                )
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.5)

    def _add_colorbar(self, fig: Figure, axis: Axes, norm: TwoSlopeNorm) -> None:
        mappable = ScalarMappable(norm=norm, cmap=plt.get_cmap("RdBu"))
        mappable.set_array([])
        colorbar = fig.colorbar(mappable, cax=axis)
        colorbar.set_ticks([-0.20, -0.10, 0.00, 0.10])
        colorbar.ax.tick_params(labelsize=6.2, length=2, width=0.4, colors=_INK)
        colorbar.outline.set_linewidth(0.4)
        colorbar.outline.set_edgecolor(_INK)
        # Short roman tag, same role as the Fig. S9(b) colorbar label.
        colorbar.ax.yaxis.set_label_position("right")
        colorbar.set_label(
            r"$\mathrm{LR}-\mathrm{RF}$",
            fontsize=6.4,
            color=_INK,
            labelpad=1.5,
        )

    def _add_legends(self, fig: Figure) -> None:
        family_handles = [
            Patch(facecolor=_view_color(view), edgecolor="none", label=family_label(view))
            for view in _FAMILY_COLUMNS
        ]
        fig.legend(
            handles=family_handles,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.992),
            ncol=4,
            frameon=False,
            fontsize=7.2,
            handlelength=1.15,
            handletextpad=0.35,
            columnspacing=0.95,
            borderaxespad=0.0,
            labelcolor=_INK,
        )
        pair_handles = [
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker=_PAIR_MARKERS[pair],
                markersize=4.4,
                markerfacecolor="#4a4a4a",
                markeredgecolor="#4a4a4a",
                label=_pair_legend(pair),
            )
            for pair in _PAIRS
        ]
        fig.legend(
            handles=pair_handles,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.942),
            ncol=3,
            frameon=False,
            fontsize=6.3,
            handlelength=1.05,
            handletextpad=0.35,
            columnspacing=1.05,
            borderaxespad=0.0,
            labelcolor=_INK,
        )

    def _add_panel_letters(self, fig: Figure, scatter: Axes, heatmap: Axes) -> None:
        for axis, letter, lift in ((scatter, "(a)", 0.004), (heatmap, "(b)", 0.050)):
            position = axis.get_position()
            fig.text(
                0.006,
                position.y1 + lift,
                letter,
                fontsize=10,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=_INK,
                fontfamily=_FONT,
            )

    @staticmethod
    def _style_data_axis(axis: Axes) -> None:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color(_INK)
            axis.spines[spine].set_linewidth(0.6)
