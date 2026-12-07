"""Manuscript Figure 3: frontier decoupling and intrinsic attribution.

Panel (a) places clean-panel Silhouette against primary-cell binary
Macro-F1 and a family-versus-full ``Delta F1`` heatmap. Panel (b) ranks the
top 15 of the 105 active descriptors by Random Forest Gini decrease and by
logistic ``||beta||_2``. Numbers are read from cached audit tables. The
figure does not refit models or rebuild graphs.

Family colors are the Fig. S7 palette in
:data:`tsg.audit.plotting.FAMILY_COLORS`.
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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import ScaledTranslation
from scipy.stats import spearmanr

from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    family_label,
    feature_axis_label,
    pair_axis_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_MUTED = "#6a6a6a"
# Darker family tones so heatmap column titles stay readable above the cells.
_HEADER_COLOR: dict[str, str] = {
    "visibility": "#1a4a78",
    "proximity": "#1c6b30",
    "transition": "#b35a00",
    "similarity": "#6b3860",
}
_CEILING_F1 = 0.999
_CEILING_X_TOL = 0.028
_CEILING_JITTER = 0.008

# Loader still reads the full matrix; the heatmap columns follow Table 2 order.
_VIEWS: tuple[str, ...] = (
    "visibility",
    "transition",
    "proximity",
    "similarity",
    "full",
)
_FAMILY_COLUMNS: tuple[str, ...] = (
    "visibility",
    "proximity",
    "transition",
    "similarity",
)
_PAIR_MARKERS: dict[str, str] = {
    "arma_correlated__lorenz": "o",
    "lorenz__rossler": "s",
    "fbm_persistent__brownian": "D",
    "logistic_weak__logistic": "^",
    "regime_switching__quasiperiodic": "v",
}
_PAIRS: tuple[str, ...] = (
    "arma_correlated__lorenz",
    "lorenz__rossler",
    "fbm_persistent__brownian",
    "logistic_weak__logistic",
    "regime_switching__quasiperiodic",
)

_CLEAN_METRICS = Path("outputs/reports/phase2_hard_frontiers/metrics.json")
_BINARY = Path(
    "outputs/n1500_snr20_bundle/paper_bundle/tables/"
    "b3_hard_critical_pairs_binary_hard.csv"
)
_GINI = Path(
    "outputs/n1500_snr20_bundle/paper_bundle/tables/b3_hard_rf_gini_importance.csv"
)
_LOGISTIC = Path(
    "outputs/n1500_snr20_bundle/paper_bundle/tables/"
    "b3_hard_logistic_l2_importance.csv"
)


@dataclass(frozen=True)
class Figure3Style:
    """Page geometry for the single-column ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches before ``bbox_inches='tight'``.
    pad_inches
        Outer padding passed to ``savefig``.
    dpi
        Fallback raster resolution. The figure itself is vector.
    top_k
        Number of descriptors shown in each attribution panel.
    """

    width_in: float = 7.16
    height_in: float = 6.70
    pad_inches: float = 0.06
    dpi: int = 300
    top_k: int = 15


@dataclass(frozen=True)
class _Geometry:
    pair: str
    view: str
    silhouette: float
    fisher_ratio: float


@dataclass(frozen=True)
class _Score:
    pair: str
    view: str
    model: str
    f1: float


@dataclass(frozen=True)
class _Attribution:
    feature: str
    family: str
    mean: float
    std: float


@dataclass(frozen=True)
class Figure3Data:
    """Cached inputs for manuscript Figure 3.

    Attributes
    ----------
    geometry
        Clean-panel pair Silhouette and Fisher ratio, one row per view.
    scores
        Primary-cell isolated binary F1, one row per view and classifier.
    gini, logistic
        Full 105-feature attributions, ranked by descending mean.
    """

    geometry: tuple[_Geometry, ...]
    scores: tuple[_Score, ...]
    gini: tuple[_Attribution, ...]
    logistic: tuple[_Attribution, ...]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _view_color(view: str) -> str:
    return FAMILY_COLORS[view]


def published_f1(value: float) -> float:
    """Return the three-decimal F1 printed in Table 4, Panel B."""
    return round(float(value), 3)


def family_delta_f1(data: Figure3Data) -> dict[tuple[str, str], float]:
    """RF specialization ``published(family) - published(full)`` for each cell.

    Differences are taken after the three-decimal rounding of Table 4 so each
    printed cell matches that table at the thousandth.

    Parameters
    ----------
    data
        Cached clean geometry and primary-cell binary scores.

    Returns
    -------
    dict
        ``(pair, family) → ΔF1`` for the four single-family columns.
    """
    deltas: dict[tuple[str, str], float] = {}
    for pair in _PAIRS:
        full = published_f1(_f1(data, pair, "full", "random_forest"))
        for view in _FAMILY_COLUMNS:
            family = published_f1(_f1(data, pair, view, "random_forest"))
            deltas[(pair, view)] = round(family - full, 3)
    return deltas


def spearman_decoupling(data: Figure3Data) -> tuple[float, float]:
    """Spearman rank correlation of clean Silhouette and primary-cell RF F1.

    The sample is the 20 single-family critical-pair points. The full matrix
    is excluded because it is not a family marker on the scatter.

    Returns
    -------
    tuple of float
        ``(rho, p_value)`` from :func:`scipy.stats.spearmanr`.
    """
    silhouette: list[float] = []
    scores: list[float] = []
    for pair in _PAIRS:
        for view in _FAMILY_COLUMNS:
            silhouette.append(_geometry_value(data, pair, view).silhouette)
            scores.append(_f1(data, pair, view, "random_forest"))
    result = spearmanr(silhouette, scores)
    return float(result.statistic), float(result.pvalue)


def _geometry_value(data: Figure3Data, pair: str, view: str) -> _Geometry:
    for row in data.geometry:
        if row.pair == pair and row.view == view:
            return row
    raise KeyError(f"No clean geometry for {pair} / {view}")


def _pair_legend(pair_id: str) -> str:
    """Compact shape key. Full Table 1 names stay on the heatmap."""
    return {
        "arma_correlated__lorenz": "ARMA–Lorenz",
        "lorenz__rossler": "Lorenz–Rössler",
        "fbm_persistent__brownian": "fBm–Brownian",
        "logistic_weak__logistic": "Weak–full logistic",
        "regime_switching__quasiperiodic": "Switching–quasiperiodic",
    }[pair_id]


def _format_delta(value: float) -> str:
    if abs(value) < 5e-4:
        return "0.000"
    return f"{value:+.3f}"


def _text_on_rgba(rgba: tuple[float, ...]) -> str:
    red, green, blue = float(rgba[0]), float(rgba[1]), float(rgba[2])
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "white" if luminance < 0.58 else _INK


def _require_descending(rows: tuple[_Attribution, ...], name: str) -> None:
    means = [row.mean for row in rows]
    if any(means[index] < means[index + 1] - 1e-9 for index in range(len(means) - 1)):
        raise ValueError(f"{name} is not sorted by descending importance")


def ceiling_display_offsets(data: Figure3Data) -> dict[tuple[str, str], float]:
    """Vertical display shifts for markers that share F1 = 1 and nearly the same x.

    The shift is at most ``0.008`` and is applied only inside a tight x-cluster.
    Isolated ceiling points stay on y = 1. Spearman uses the unshifted scores.

    Returns
    -------
    dict
        ``(pair, family) → dy`` for the points that would otherwise overlap.
    """
    ceiling: list[tuple[float, str, str]] = []
    for pair in _PAIRS:
        for view in _FAMILY_COLUMNS:
            score = _f1(data, pair, view, "random_forest")
            if score >= _CEILING_F1:
                ceiling.append((_geometry_value(data, pair, view).silhouette, pair, view))
    ceiling.sort(key=lambda item: item[0])
    offsets: dict[tuple[str, str], float] = {}
    cluster: list[tuple[float, str, str]] = []

    def _flush(group: list[tuple[float, str, str]]) -> None:
        if len(group) < 2:
            return
        for index, (_, pair, view) in enumerate(group):
            sign = -1.0 if index % 2 == 0 else 1.0
            offsets[(pair, view)] = sign * _CEILING_JITTER

    for item in ceiling:
        if cluster and item[0] - cluster[-1][0] > _CEILING_X_TOL:
            _flush(cluster)
            cluster = []
        cluster.append(item)
    _flush(cluster)
    return offsets


def _f1(data: Figure3Data, pair: str, view: str, model: str) -> float:
    hits = [
        row.f1
        for row in data.scores
        if row.pair == pair and row.view == view and row.model == model
    ]
    if len(hits) != 1 or not np.isfinite(hits[0]):
        raise ValueError(f"Missing binary F1 for {pair} / {view} / {model}")
    return float(hits[0])


def _validate_section_41(data: Figure3Data) -> None:
    """Reject a cache that contradicts the specialization claims in Section 4.1."""
    for model in ("random_forest", "logistic"):
        lead = _f1(data, "arma_correlated__lorenz", "similarity", model)
        rivals = [
            _f1(data, "arma_correlated__lorenz", view, model)
            for view in _VIEWS
            if view != "similarity"
        ]
        if lead + 1e-12 < max(rivals) or round(lead, 3) != 0.975:
            raise ValueError(
                "Similarity does not lead (Correlated ARMA, Lorenz flow) "
                f"under {model} (F1={lead:.4f})"
            )
    visibility = _f1(
        data, "regime_switching__quasiperiodic", "visibility", "random_forest"
    )
    if abs(visibility - 1.0) > 1e-9:
        raise ValueError(
            "Visibility does not resolve (Regime switching, Quasiperiodic) "
            f"under RF (F1={visibility:.4f})"
        )
    for view in _VIEWS:
        if view == "visibility":
            continue
        other = _f1(
            data, "regime_switching__quasiperiodic", view, "random_forest"
        )
        if other >= visibility - 1e-12:
            raise ValueError(
                f"{view} matches Visibility on (Regime switching, Quasiperiodic)"
            )
    full = _f1(data, "fbm_persistent__brownian", "full", "random_forest")
    proximity = _f1(data, "fbm_persistent__brownian", "proximity", "random_forest")
    visibility_fbm = _f1(
        data, "fbm_persistent__brownian", "visibility", "random_forest"
    )
    if not (proximity > full and visibility_fbm > full):
        raise ValueError(
            "Proximity and Visibility do not beat Full on "
            "(Persistent fBm, Brownian motion)"
        )
    if round(proximity, 3) != 0.834 or round(visibility_fbm, 3) != 0.818:
        raise ValueError(
            "Primary-cell fBm F1 does not match Table 1 Panel B "
            f"(Proximity={proximity:.4f}, Visibility={visibility_fbm:.4f})"
        )
    if round(full, 3) != 0.793:
        raise ValueError(f"Full-matrix fBm RF F1 is {full:.4f}, expected 0.793")
    expected_positive = {
        ("arma_correlated__lorenz", "similarity"): 0.028,
        ("fbm_persistent__brownian", "proximity"): 0.041,
        ("fbm_persistent__brownian", "visibility"): 0.025,
        ("regime_switching__quasiperiodic", "visibility"): 0.050,
    }
    deltas = family_delta_f1(data)
    positive = {key: value for key, value in deltas.items() if value > 0.0}
    if positive != expected_positive:
        raise ValueError(f"Positive ΔF1 cells are {positive}, expected {expected_positive}")
    if deltas[("regime_switching__quasiperiodic", "transition")] != -0.236:
        raise ValueError("Regime-switching Transition ΔF1 is not −0.236")
    top_gini = data.gini[:15]
    if any(row.family == "similarity" for row in top_gini):
        raise ValueError("Similarity appears in the RF Gini top 15")
    expected_leaders = (
        "visibility__NVG__c_avg",
        "visibility__NVG__assortativity_r",
        "proximity__RN__c_avg",
    )
    observed = tuple(row.feature for row in data.gini[:3])
    if observed != expected_leaders:
        raise ValueError(f"RF Gini leaders are {observed}, expected {expected_leaders}")
    logistic_families = {row.family for row in data.logistic[:15]}
    if logistic_families != set(FAMILY_COLORS):
        raise ValueError(
            "LR top 15 does not cover all four families: "
            f"{sorted(logistic_families)}"
        )


def load_figure3_data(root: Path | None = None) -> Figure3Data:
    """Load clean-panel geometry and primary-cell scores from cached artifacts.

    Parameters
    ----------
    root
        Repository root. Defaults to the tree that contains this module.

    Returns
    -------
    Figure3Data
        Validated rows. Raises ``ValueError`` when the cache disagrees with
        Section 4.1 or is not the clean / primary pair of ensembles.

    Raises
    ------
    FileNotFoundError
        A required cache file is absent. The loader never rebuilds graphs.
    """
    root = Path(root) if root is not None else _repo_root()
    metrics_path = root / _CLEAN_METRICS
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Clean-panel metrics are not cached at {metrics_path}. "
            "Figure 3 does not recompute geometry."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = metrics["config"]
    if int(config["n_steps"]) != 1500 or int(config["n_realizations"]) != 30:
        raise ValueError(
            "Clean-panel metrics are not the N=1500, R=30 ensemble "
            f"(found N={config.get('n_steps')}, R={config.get('n_realizations')})"
        )
    geometry_map = metrics["geometry"]["critical_pair_geometry_by_view"]
    geometry: list[_Geometry] = []
    for pair in _PAIRS:
        for view in _VIEWS:
            record = geometry_map[view][pair]
            silhouette = float(record["pair_silhouette"])
            fisher = float(record["fisher_ratio"])
            if not np.isfinite(silhouette) or not np.isfinite(fisher) or fisher <= 0.0:
                raise ValueError(f"Unusable clean geometry for {pair} / {view}")
            geometry.append(
                _Geometry(
                    pair=pair,
                    view=view,
                    silhouette=silhouette,
                    fisher_ratio=fisher,
                )
            )
    binary = pd.read_csv(root / _BINARY)
    if set(binary["n_steps"].astype(int)) != {1500} or set(binary["snr_db"].astype(float)) != {20.0}:
        raise ValueError("Binary critical-pair table is not the primary cell")
    scores: list[_Score] = []
    for pair in _PAIRS:
        for view in _VIEWS:
            for model in ("random_forest", "logistic"):
                hit = binary[
                    (binary["pair"] == pair)
                    & (binary["view"] == view)
                    & (binary["model"] == model)
                ]
                if len(hit) != 1:
                    raise ValueError(f"Expected one binary row for {pair}/{view}/{model}")
                scores.append(
                    _Score(
                        pair=pair,
                        view=view,
                        model=model,
                        f1=float(hit.iloc[0]["f1"]),
                    )
                )
    gini = _read_attribution(root / _GINI, "Gini")
    logistic = _read_attribution(root / _LOGISTIC, "logistic L2")
    data = Figure3Data(
        geometry=tuple(geometry),
        scores=tuple(scores),
        gini=gini,
        logistic=logistic,
    )
    _validate_section_41(data)
    logger.info(
        "Figure 3 cache: clean geometry pairs=%d, primary binary rows=%d, "
        "Gini features=%d, logistic features=%d",
        len(_PAIRS),
        len(scores),
        len(gini),
        len(logistic),
    )
    return data


def _read_attribution(path: Path, name: str) -> tuple[_Attribution, ...]:
    frame = pd.read_csv(path)
    if len(frame) != 105:
        raise ValueError(f"{name} table has {len(frame)} rows, expected 105")
    rows = tuple(
        _Attribution(
            feature=str(row.feature),
            family=str(row.family),
            mean=float(row.importance_mean),
            std=float(row.importance_std),
        )
        for row in frame.itertuples(index=False)
    )
    _require_descending(rows, name)
    return rows


class ManuscriptFigure3:
    """Two-panel critical-frontier figure for the results section."""

    def __init__(
        self,
        data: Figure3Data,
        style: Figure3Style | None = None,
    ) -> None:
        self.data = data
        self.style = style or Figure3Style()

    def build(self) -> Figure:
        """Return the figure with no global title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        style = self.style
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [_FONT]
        plt.rcParams["mathtext.fontset"] = "dejavusans"
        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42
        fig = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        grid = fig.add_gridspec(
            2,
            1,
            height_ratios=(1.12, 1.12),
            left=0.195,
            right=0.91,
            top=0.855,
            bottom=0.068,
            hspace=0.42,
        )
        upper = grid[0].subgridspec(1, 2, width_ratios=(1.08, 1.18), wspace=0.52)
        lower = grid[1].subgridspec(1, 2, wspace=0.55)
        ax_scatter = fig.add_subplot(upper[0, 0])
        ax_heat = fig.add_subplot(upper[0, 1])
        ax_gini = fig.add_subplot(lower[0, 0])
        ax_beta = fig.add_subplot(lower[0, 1])
        self._draw_scatter(ax_scatter)
        self._draw_delta_heatmap(fig, ax_heat)
        self._draw_attribution(
            ax_gini,
            self.data.gini,
            "Mean Gini impurity decrease",
            "Random Forest",
        )
        self._draw_attribution(
            ax_beta,
            self.data.logistic,
            r"$\|\beta\|_2$ across classes",
            "Logistic Regression",
        )
        self._add_legend(fig)
        self._add_panel_letters(fig, ax_scatter, ax_gini)
        rho, p_value = spearman_decoupling(self.data)
        logger.info("Figure 3 Spearman rho=%.4f p=%.4g", rho, p_value)
        logger.info(
            "Built Figure 3 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_3.pdf``.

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

    def _draw_scatter(self, axis: Axes) -> None:
        """Clean Silhouette against primary-cell RF Macro-F1, 20 family–pair points."""
        offsets = ceiling_display_offsets(self.data)
        for pair in _PAIRS:
            marker = _PAIR_MARKERS[pair]
            for view in _FAMILY_COLUMNS:
                geometry = _geometry_value(self.data, pair, view)
                score = _f1(self.data, pair, view, "random_forest")
                axis.scatter(
                    geometry.silhouette,
                    score + offsets.get((pair, view), 0.0),
                    s=38,
                    marker=marker,
                    c=_view_color(view),
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4 if (pair, view) == ("arma_correlated__lorenz", "similarity") else 3,
                )
        axis.set_xlim(-0.04, 0.72)
        axis.set_ylim(0.60, 1.06)
        axis.set_xticks([0.0, 0.2, 0.4, 0.6])
        axis.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
        axis.set_xlabel("Pairwise Silhouette (clean panel)", fontsize=8, color=_INK)
        axis.set_ylabel("Binary Macro-F1 (RF, primary cell)", fontsize=8, color=_INK)
        axis.tick_params(labelsize=7, colors=_INK, length=3, width=0.5)
        axis.grid(True, lw=0.35, color="#d5d5d5", zorder=0)
        axis.set_axisbelow(True)
        self._style_data_axis(axis)
        rho, p_value = spearman_decoupling(self.data)
        if p_value >= 0.001:
            p_text = f"{p_value:.3f}"
        else:
            p_text = f"{p_value:.1e}"
        axis.text(
            0.69,
            0.625,
            f"Spearman $\\rho$ = {rho:.2f}\n$p$ = {p_text}",
            ha="right",
            va="bottom",
            fontsize=7.2,
            color=_INK,
            zorder=4,
        )
        self._annotate_decoupling(axis)

    def _annotate_decoupling(self, axis: Axes) -> None:
        """Three leader-line callouts for the clean-geometry versus noisy-F1 gap."""
        leader = {
            "arrowstyle": "-",
            "color": "#333333",
            "lw": 0.6,
            "shrinkA": 0.5,
            "shrinkB": 2.5,
        }
        similarity = _geometry_value(self.data, "arma_correlated__lorenz", "similarity")
        similarity_f1 = _f1(self.data, "arma_correlated__lorenz", "similarity", "random_forest")
        # Anchor on the circle's right rim so the leader cannot land on the
        # neighboring Lorenz–Rössler square, which sits 0.015 to the left.
        axis.annotate(
            "Similarity\n0.975",
            xy=(similarity.silhouette + 0.016, similarity_f1),
            xytext=(similarity.silhouette + 0.075, similarity_f1 - 0.012),
            textcoords="data",
            fontsize=6.3,
            color=_INK,
            ha="left",
            va="center",
            arrowprops={**leader, "shrinkB": 0.0},
            zorder=5,
            annotation_clip=False,
        )
        proximity = _geometry_value(self.data, "fbm_persistent__brownian", "proximity")
        proximity_f1 = _f1(self.data, "fbm_persistent__brownian", "proximity", "random_forest")
        axis.annotate(
            "Proximity\n0.834",
            xy=(proximity.silhouette, proximity_f1),
            xytext=(0.02, 0.87),
            textcoords="data",
            fontsize=6.3,
            color=_INK,
            ha="left",
            va="center",
            arrowprops=leader,
            zorder=5,
            annotation_clip=False,
        )
        transition = _geometry_value(self.data, "arma_correlated__lorenz", "transition")
        transition_f1 = _f1(self.data, "arma_correlated__lorenz", "transition", "random_forest")
        axis.annotate(
            "Transition\n0.887",
            xy=(transition.silhouette, transition_f1),
            xytext=(0, -28),
            textcoords="offset points",
            fontsize=6.3,
            color=_INK,
            ha="center",
            va="center",
            arrowprops=leader,
            zorder=5,
            annotation_clip=False,
        )

    def _draw_delta_heatmap(self, fig: Figure, axis: Axes) -> None:
        """Family minus full-matrix RF ΔF1, diverging about zero."""
        deltas = family_delta_f1(self.data)
        matrix = np.array(
            [[deltas[(pair, view)] for view in _FAMILY_COLUMNS] for pair in _PAIRS],
            dtype=float,
        )
        norm = TwoSlopeNorm(
            vmin=float(np.min(matrix)),
            vcenter=0.0,
            vmax=float(np.max(matrix)),
        )
        image = axis.imshow(
            matrix,
            cmap="RdBu",
            norm=norm,
            aspect="auto",
            interpolation="nearest",
            origin="upper",
        )
        image.set_rasterized(True)
        axis.set_xticks(range(len(_FAMILY_COLUMNS)))
        axis.set_xticklabels([])
        axis.tick_params(axis="x", length=0)
        axis.set_yticks(range(len(_PAIRS)))
        axis.set_yticklabels([])
        axis.tick_params(axis="y", length=0)
        stroke = axis.transData + ScaledTranslation(0, 2.2 / 72.0, fig.dpi_scale_trans)
        for column, view in enumerate(_FAMILY_COLUMNS):
            axis.plot(
                [column - 0.22, column + 0.22],
                [-0.5, -0.5],
                color=_view_color(view),
                lw=1.8,
                clip_on=False,
                solid_capstyle="butt",
                transform=stroke,
                zorder=6,
            )
            axis.annotate(
                family_label(view),
                xy=(column, -0.5),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5.5,
                fontweight="bold",
                color=_HEADER_COLOR[view],
                clip_on=False,
                annotation_clip=False,
                zorder=6,
            )
        for row, pair in enumerate(_PAIRS):
            full = published_f1(_f1(self.data, pair, "full", "random_forest"))
            axis.text(
                -0.03,
                row,
                pair_axis_label(pair),
                ha="right",
                va="bottom",
                fontsize=5.7,
                color=_INK,
                linespacing=0.92,
                clip_on=False,
                transform=axis.get_yaxis_transform(),
            )
            axis.text(
                -0.03,
                row,
                f"Full = {full:.3f}",
                ha="right",
                va="top",
                fontsize=5.3,
                color=_MUTED,
                clip_on=False,
                transform=axis.get_yaxis_transform(),
            )
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = float(matrix[row, column])
                color = _text_on_rgba(tuple(image.cmap(image.norm(value))))
                axis.text(
                    column,
                    row,
                    _format_delta(value),
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color=color,
                    fontweight="bold" if value > 0.0 else "regular",
                    zorder=5,
                )
                if value > 0.0:
                    box = (column - 0.40, row - 0.36)
                    # White halo under a dark stroke: the halo stays visible on
                    # the saturated blue cells (+0.041, +0.050).
                    axis.add_patch(
                        Rectangle(
                            box,
                            0.80,
                            0.72,
                            fill=False,
                            edgecolor="white",
                            linewidth=1.9,
                            zorder=4,
                        )
                    )
                    axis.add_patch(
                        Rectangle(
                            box,
                            0.80,
                            0.72,
                            fill=False,
                            edgecolor=_INK,
                            linewidth=0.7,
                            zorder=5,
                        )
                    )
        for spine in axis.spines.values():
            spine.set_color(_INK)
            spine.set_linewidth(0.5)
        colorbar = fig.colorbar(image, ax=axis, fraction=0.052, pad=0.03)
        colorbar.set_ticks([-0.20, -0.10, 0.0, 0.05])
        colorbar.set_label(
            r"$\Delta\mathrm{F1}$ (family $-$ Full)",
            fontsize=7.2,
            color=_INK,
        )
        colorbar.ax.tick_params(labelsize=6.4, length=2, width=0.4, colors=_INK)
        colorbar.outline.set_linewidth(0.4)

    def _draw_attribution(
        self,
        axis: Axes,
        rows: tuple[_Attribution, ...],
        xlabel: str,
        title: str,
    ) -> None:
        """Horizontal top-15 bars. Whiskers are the cached per-fold SD."""
        top = list(rows[: self.style.top_k])[::-1]
        positions = np.arange(len(top), dtype=float)
        axis.barh(
            positions,
            [row.mean for row in top],
            xerr=[row.std for row in top],
            color=[_view_color(row.family) for row in top],
            edgecolor="white",
            linewidth=0.4,
            height=0.72,
            capsize=1.4,
            ecolor="#555555",
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            zorder=2,
        )
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [feature_axis_label(row.feature) for row in top],
            fontsize=7,
            color=_INK,
        )
        axis.set_xlabel(xlabel, fontsize=8, color=_INK)
        axis.set_title(title, fontsize=9, color=_INK, loc="left", pad=3)
        axis.set_ylim(-0.55, len(top) - 0.45)
        ceiling = max(row.mean + row.std for row in top)
        if "beta" in xlabel:
            axis.set_xlim(0.0, 1.62)
            axis.set_xticks([0.0, 0.5, 1.0, 1.5])
        else:
            axis.set_xlim(0.0, max(0.066, ceiling * 1.08))
            axis.set_xticks([0.0, 0.02, 0.04, 0.06])
        axis.tick_params(axis="x", labelsize=7, colors=_INK, length=3, width=0.5)
        axis.xaxis.grid(True, lw=0.35, color="#d5d5d5", zorder=0)
        axis.set_axisbelow(True)
        self._style_data_axis(axis)
        axis.tick_params(axis="y", length=0, pad=2)

    def _style_data_axis(self, axis: Axes) -> None:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color(_INK)
            axis.spines[spine].set_linewidth(0.6)

    def _add_legend(self, fig: Figure) -> None:
        """Shared dual key: family colour (row 1) and critical-pair shape (row 2)."""
        family_handles = [
            Patch(
                facecolor=_view_color(view),
                edgecolor="none",
                label=family_label(view),
            )
            for view in _FAMILY_COLUMNS
        ]
        fig.legend(
            handles=family_handles,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.998),
            ncol=4,
            frameon=False,
            fontsize=7.5,
            handlelength=1.2,
            handletextpad=0.4,
            columnspacing=1.15,
            borderaxespad=0.0,
        )
        pair_handles = [
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker=_PAIR_MARKERS[pair],
                markersize=4.2,
                markerfacecolor="#4a4a4a",
                markeredgecolor="#4a4a4a",
                label=_pair_legend(pair),
            )
            for pair in _PAIRS
        ]
        fig.legend(
            handles=pair_handles,
            loc="upper center",
            bbox_to_anchor=(0.52, 0.952),
            ncol=3,
            frameon=False,
            fontsize=5.9,
            handlelength=1.0,
            handletextpad=0.35,
            columnspacing=1.6,
            labelspacing=0.6,
            borderaxespad=0.0,
        )

    def _add_panel_letters(self, fig: Figure, ax_upper: Axes, ax_lower: Axes) -> None:
        for axis, letter in ((ax_upper, "(a)"), (ax_lower, "(b)")):
            position = axis.get_position()
            fig.text(
                0.006,
                position.y1 + 0.004,
                letter,
                fontsize=11,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=_INK,
                fontfamily=_FONT,
            )

