"""Supplementary Figure S2, first critical-frontier companion to Figure 3(a).

Panel (a) shows the clean-geometry pair Silhouette and Fisher ratio that
Figure 3 no longer plots against classification scores. Panel (b) shows the
degree and cohesion distributions averaged across NVG, HVG, RN, and kNN.
Family-level confusion and the logistic-versus-random-forest contrast are
left for Figure S3. Numbers are read from the cached clean-geometry audit.
Graphs and classifiers are not refit.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from tsg.audit.manuscript_figure2 import _apply_font, _save_figure
from tsg.audit.manuscript_figure3 import _PAIR_MARKERS, _PAIRS, load_figure3_data
from tsg.audit.plotting import FAMILY_COLORS, REGIME_COLORS
from tsg.audit.publication_labels import family_label, pair_axis_label, regime_label

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_GRID = "#d5d5d5"
_CLEAN_METRICS = Path("outputs/reports/phase2_hard_frontiers/metrics.json")
_CLEAN_RECORDS = Path("outputs/reports/phase2_hard_frontiers/data/records.pkl")

# Bottom-to-top within each pair row. Matches the Fig. 3(a) family order
# and appends the full matrix, which that scatter omits.
_VIEWS: tuple[str, ...] = (
    "visibility",
    "proximity",
    "transition",
    "similarity",
    "full",
)
_DODGE: dict[str, float] = {
    "visibility": -0.30,
    "proximity": -0.15,
    "transition": 0.0,
    "similarity": 0.15,
    "full": 0.30,
}
_DEGREE_METHODS: tuple[str, ...] = ("NVG", "HVG", "RN", "kNN")
_DESCRIPTORS: tuple[str, ...] = ("cv_k", "h_pk", "skew_k", "c_avg")
_DESCRIPTOR_MATH: dict[str, str] = {
    "cv_k": r"$\mathrm{CV}_{k}$",
    "h_pk": r"$H_{k}$ (nats)",
    "skew_k": r"$\gamma_{k}$",
    "c_avg": r"$\bar{C}$",
}
_DESCRIPTOR_TICKS: dict[str, tuple[float, ...]] = {
    "cv_k": (0.3, 0.4, 0.5, 0.6, 0.7),
    "h_pk": (2.2, 2.4, 2.6, 2.8, 3.0, 3.2),
    "skew_k": (1.0, 2.0, 3.0, 4.0),
    "c_avg": (0.4, 0.5, 0.6, 0.7),
}
# Adjacent members of each Table 1 Panel B pair. Lorenz flow is stored once,
# between its two partners.
_REGIMES: tuple[str, ...] = (
    "arma_correlated",
    "lorenz",
    "rossler",
    "fbm_persistent",
    "brownian",
    "logistic_weak",
    "logistic",
    "regime_switching",
    "quasiperiodic",
)


@dataclass(frozen=True)
class FigureS2Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the class text width
        used by Figure S1, so a font size set here is the size printed by
        ``\\includegraphics[width=\\textwidth]``.
    pad_inches
        Outer padding passed to ``savefig``.
    dpi
        Raster fallback. Marks and boxes stay vector.
    """

    width_in: float = 6.48
    height_in: float = 5.58
    pad_inches: float = 0.04
    dpi: int = 300


@dataclass(frozen=True)
class _GeometryPoint:
    pair: str
    view: str
    silhouette: float
    fisher_ratio: float


@dataclass(frozen=True)
class _DescriptorSample:
    regime: str
    descriptor: str
    values: tuple[float, ...]


@dataclass(frozen=True)
class FigureS2Data:
    """Clean-panel inputs for supplementary Figure S2.

    Attributes
    ----------
    geometry
        One row per critical pair and descriptor view, including ``full``.
    samples
        Thirty clean-panel realizations per regime and descriptor.
    n_steps, n_realizations
        Ensemble size of the clean geometry panel.
    spearman_rho, spearman_p
        Rank correlation of Silhouette and Fisher on the 20 family--pair
        points. The full-matrix points are excluded, matching Figure 3(a).
    """

    geometry: tuple[_GeometryPoint, ...]
    samples: tuple[_DescriptorSample, ...]
    n_steps: int
    n_realizations: int
    spearman_rho: float
    spearman_p: float


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _view_color(view: str) -> str:
    if view == "full":
        return _FULL
    return FAMILY_COLORS[view]


def _pair_row_label(pair_id: str) -> str:
    """Two-line Table 1 names with the same ``vs`` connector as Fig. 3(a)."""
    return pair_axis_label(pair_id)


def _require_finite(value: float, label: str) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Non-finite {label}")
    return number


def load_figure_s2_data(root: Path | None = None) -> FigureS2Data:
    """Load clean-panel geometry and degree summaries from the audit cache.

    Parameters
    ----------
    root
        Repository root. Defaults to the tree that contains this module.

    Returns
    -------
    FigureS2Data
        Validated rows. Raises ``ValueError`` when the cache is not the
        clean geometry panel or disagrees with the Figure 3 geometry.

    Raises
    ------
    FileNotFoundError
        A required cache file is absent. The loader never rebuilds graphs.
    """
    root = Path(root) if root is not None else _repo_root()
    metrics_path = root / _CLEAN_METRICS
    records_path = root / _CLEAN_RECORDS
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Clean-panel metrics are not cached at {metrics_path}. "
            "Figure S2 does not recompute geometry."
        )
    if not records_path.is_file():
        raise FileNotFoundError(
            f"Clean-panel records are not cached at {records_path}. "
            "Figure S2 does not rebuild graphs."
        )
    figure3 = load_figure3_data(root)
    geometry = tuple(
        _GeometryPoint(
            pair=row.pair,
            view=row.view,
            silhouette=_require_finite(row.silhouette, f"Silhouette {row.pair}/{row.view}"),
            fisher_ratio=_require_finite(row.fisher_ratio, f"Fisher {row.pair}/{row.view}"),
        )
        for row in figure3.geometry
    )
    if len(geometry) != len(_PAIRS) * len(_VIEWS):
        raise ValueError(
            f"Expected {len(_PAIRS) * len(_VIEWS)} geometry rows, found {len(geometry)}"
        )
    if any(row.fisher_ratio <= 0.0 for row in geometry):
        raise ValueError("Clean-panel Fisher ratio is not strictly positive")

    with records_path.open("rb") as handle:
        records = pickle.load(handle)
    if not isinstance(records, list) or len(records) != 12 * 30:
        raise ValueError(
            "Clean-panel records are not the 12 × 30 ensemble "
            f"(found {len(records) if isinstance(records, list) else type(records)})"
        )
    samples = _descriptor_samples(records)
    family_rows = [row for row in geometry if row.view != "full"]
    rho, p_value = spearmanr(
        [row.silhouette for row in family_rows],
        [row.fisher_ratio for row in family_rows],
    )
    data = FigureS2Data(
        geometry=geometry,
        samples=samples,
        n_steps=1500,
        n_realizations=30,
        spearman_rho=float(rho),
        spearman_p=float(p_value),
    )
    _validate(data, records)
    logger.info(
        "Figure S2 cache: geometry rows=%d, descriptor samples=%d, Spearman rho=%.4f",
        len(data.geometry),
        len(data.samples),
        data.spearman_rho,
    )
    return data


def _descriptor_samples(records: list[dict]) -> tuple[_DescriptorSample, ...]:
    """Mean of NVG, HVG, RN, and kNN for each focus regime and descriptor."""
    grouped: dict[tuple[str, str], list[float]] = {
        (regime, descriptor): [] for regime in _REGIMES for descriptor in _DESCRIPTORS
    }
    for record in records:
        regime = str(record["dataset_id"])
        if regime not in grouped and regime not in _REGIMES:
            continue
        if regime not in _REGIMES:
            continue
        if int(record["series_length"]) != 1500:
            raise ValueError(f"Record length is not 1500 for {regime}")
        matrix: pd.DataFrame = record["matrix"]
        for descriptor in _DESCRIPTORS:
            parts = []
            for method in _DEGREE_METHODS:
                value = float(matrix.loc[descriptor, method])
                if not np.isfinite(value):
                    raise ValueError(
                        f"Non-finite {descriptor} on {method} for {regime} "
                        f"realization {record['realization']}"
                    )
                parts.append(value)
            grouped[(regime, descriptor)].append(float(np.mean(parts)))
    samples: list[_DescriptorSample] = []
    for regime in _REGIMES:
        for descriptor in _DESCRIPTORS:
            values = tuple(grouped[(regime, descriptor)])
            if len(values) != 30:
                raise ValueError(
                    f"{regime} / {descriptor} has {len(values)} realizations, expected 30"
                )
            samples.append(
                _DescriptorSample(regime=regime, descriptor=descriptor, values=values)
            )
    return tuple(samples)


def _validate(data: FigureS2Data, records: list[dict]) -> None:
    lengths = {int(record["series_length"]) for record in records}
    if lengths != {1500}:
        raise ValueError(f"Clean-panel series lengths are {sorted(lengths)}")
    counts = {str(record["dataset_id"]): 0 for record in records}
    for record in records:
        counts[str(record["dataset_id"])] += 1
    if any(count != 30 for count in counts.values()) or len(counts) != 12:
        raise ValueError(f"Clean-panel regime counts are {counts}")
    if len(data.samples) != len(_REGIMES) * len(_DESCRIPTORS):
        raise ValueError("Descriptor sample grid is incomplete")
    if not np.isfinite(data.spearman_rho) or not (0.90 <= data.spearman_rho <= 0.93):
        raise ValueError(
            f"Family-point Spearman rho is {data.spearman_rho:.4f}, expected about 0.92"
        )


def _sample(data: FigureS2Data, regime: str, descriptor: str) -> np.ndarray:
    for sample in data.samples:
        if sample.regime == regime and sample.descriptor == descriptor:
            return np.asarray(sample.values, dtype=float)
    raise KeyError(f"No sample for {regime} / {descriptor}")


class ManuscriptFigureS2:
    """Two-panel clean-geometry figure for the supplementary results."""

    def __init__(
        self,
        data: FigureS2Data,
        style: FigureS2Style | None = None,
    ) -> None:
        self.data = data
        self.style = style or FigureS2Style()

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
        silhouette, fisher = self._add_geometry_axes(fig)
        boxes = self._add_descriptor_axes(fig)
        self._draw_geometry(silhouette, "silhouette")
        self._draw_geometry(fisher, "fisher")
        for axis, descriptor in zip(boxes, _DESCRIPTORS, strict=True):
            self._draw_descriptor(axis, descriptor)
        self._add_family_legend(fig)
        self._add_panel_letters(fig, silhouette, boxes[0])
        logger.info(
            "Built Figure S2 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S2.pdf``.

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

    def _rect(
        self,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
    ) -> tuple[float, float, float, float]:
        style = self.style
        return (
            x_in / style.width_in,
            y_in / style.height_in,
            w_in / style.width_in,
            h_in / style.height_in,
        )

    def _add_geometry_axes(self, fig: Figure) -> tuple[Axes, Axes]:
        left = fig.add_axes(self._rect(1.32, 3.82, 2.40, 1.42))
        right = fig.add_axes(self._rect(3.94, 3.82, 2.40, 1.42))
        return left, right

    def _add_descriptor_axes(self, fig: Figure) -> tuple[Axes, Axes, Axes, Axes]:
        # Two columns with own regime labels; larger vertical gap so the
        # upper-row x labels (CV_k, H_k) clear the lower-row regime ticks.
        specs = (
            (0.04, 2.12),
            (3.30, 2.12),
            (0.04, 0.30),
            (3.30, 0.30),
        )
        axes = tuple(
            fig.add_axes(self._rect(x_in + 1.20, y_in, 1.88, 1.22)) for x_in, y_in in specs
        )
        return axes[0], axes[1], axes[2], axes[3]

    def _draw_geometry(self, axis: Axes, metric: str) -> None:
        for index, pair in enumerate(_PAIRS):
            if index % 2 == 0:
                axis.axhspan(
                    index - 0.48,
                    index + 0.48,
                    color="#f4f4f4",
                    zorder=0,
                    linewidth=0,
                )
            for view in _VIEWS:
                point = self._geometry_point(pair, view)
                value = point.silhouette if metric == "silhouette" else point.fisher_ratio
                axis.scatter(
                    [value],
                    [index + _DODGE[view]],
                    s=22,
                    marker=_PAIR_MARKERS[pair],
                    c=_view_color(view),
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=3,
                )
        labels = [_pair_row_label(pair) for pair in _PAIRS]
        axis.set_yticks(list(range(len(_PAIRS))))
        axis.set_yticklabels(labels, fontsize=6.7, color=_INK)
        axis.set_ylim(-0.55, len(_PAIRS) - 0.45)
        axis.invert_yaxis()
        axis.tick_params(axis="y", length=0, pad=2)
        axis.tick_params(axis="x", labelsize=7, colors=_INK, length=3, width=0.5)
        if metric == "silhouette":
            axis.set_xlim(-0.02, 0.78)
            axis.set_xticks([0.0, 0.2, 0.4, 0.6])
            axis.set_xlabel("Pairwise Silhouette", fontsize=8, color=_INK, labelpad=2)
        else:
            axis.set_xscale("log")
            axis.set_xlim(1.8, 420.0)
            axis.set_xticks([3, 10, 30, 100, 300])
            axis.set_xticklabels(["3", "10", "30", "100", "300"])
            axis.set_xlabel(
                "Pairwise Fisher ratio (log scale)",
                fontsize=8,
                color=_INK,
                labelpad=2,
            )
            axis.tick_params(axis="y", labelleft=False)
            axis.minorticks_off()
        axis.xaxis.grid(True, lw=0.35, color=_GRID, zorder=0)
        axis.set_axisbelow(True)
        self._style_axis(axis)

    def _draw_descriptor(self, axis: Axes, descriptor: str) -> None:
        series = [_sample(self.data, regime, descriptor) for regime in _REGIMES]
        positions = list(range(len(_REGIMES)))
        drawn = axis.boxplot(
            series,
            orientation="horizontal",
            positions=positions,
            widths=0.62,
            patch_artist=True,
            whis=1.5,
            showfliers=True,
            medianprops={"color": _INK, "linewidth": 0.9},
            whiskerprops={"color": "#333333", "linewidth": 0.6},
            capprops={"color": "#333333", "linewidth": 0.6},
            flierprops={
                "marker": "o",
                "markerfacecolor": "none",
                "markeredgecolor": "#333333",
                "markersize": 2.6,
                "linestyle": "none",
            },
        )
        for patch, regime in zip(drawn["boxes"], _REGIMES, strict=True):
            patch.set_facecolor(REGIME_COLORS[regime])
            patch.set_edgecolor("#333333")
            patch.set_linewidth(0.45)
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [regime_label(regime) for regime in _REGIMES],
            fontsize=6.6,
            color=_INK,
        )
        axis.invert_yaxis()
        axis.tick_params(axis="y", length=0, pad=1.5)
        axis.tick_params(axis="x", labelsize=7, colors=_INK, length=2.5, width=0.5)
        axis.set_xlabel(_DESCRIPTOR_MATH[descriptor], fontsize=8.2, color=_INK, labelpad=3)
        lo = float(min(np.min(block) for block in series))
        hi = float(max(np.max(block) for block in series))
        pad = 0.08 * (hi - lo)
        axis.set_xlim(lo - pad, hi + pad)
        axis.set_xticks(list(_DESCRIPTOR_TICKS[descriptor]))
        axis.xaxis.grid(True, lw=0.35, color=_GRID, zorder=0)
        axis.set_axisbelow(True)
        self._style_axis(axis)

    def _geometry_point(self, pair: str, view: str) -> _GeometryPoint:
        for point in self.data.geometry:
            if point.pair == pair and point.view == view:
                return point
        raise KeyError(f"No geometry for {pair} / {view}")

    def _add_family_legend(self, fig: Figure) -> None:
        handles: list[Patch | Line2D] = [
            Patch(facecolor=_view_color(view), edgecolor="none", label=family_label(view))
            for view in _VIEWS
            if view != "full"
        ]
        handles.append(Patch(facecolor=_FULL, edgecolor="none", label="Full"))
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.62, 0.992),
            ncol=5,
            frameon=False,
            fontsize=7.2,
            handlelength=1.15,
            handletextpad=0.35,
            columnspacing=0.85,
            borderaxespad=0.0,
            labelcolor=_INK,
        )

    def _add_panel_letters(self, fig: Figure, geometry: Axes, descriptor: Axes) -> None:
        for letter, axis, lift in (("(a)", geometry, 0.012), ("(b)", descriptor, 0.006)):
            position = axis.get_position()
            fig.text(
                0.004,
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
    def _style_axis(axis: Axes) -> None:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color(_INK)
            axis.spines[spine].set_linewidth(0.6)
