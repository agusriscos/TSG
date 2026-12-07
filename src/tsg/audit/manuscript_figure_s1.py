"""Supplementary Figure S1, companion to manuscript Figure 2(a).

Panel (a) is the same PC1--PC2 plane colored by the four dynamic
macro-groups, with Gaussian 95% ellipses and the macro-group Silhouette.
Panel (b) magnifies the window in which continuous chaotic flows, correlated
ARMA, quasiperiodic oscillations, and regime switching overlap, and in which
Brownian motion joins persistent fBm. Scores are recomputed from the
sanitized primary-cell matrix (StandardScaler + PCA). Graphs and classifiers
are not refit.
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
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from tsg.audit.artifacts import load_features_npz
from tsg.audit.config import AuditConfig
from tsg.audit.geometry import analyze_geometry
from tsg.audit.information import DYNAMIC_GROUPS
from tsg.audit.manuscript_figure2 import (
    _FONT,
    _INK,
    _apply_font,
    _ellipse_95,
    _save_figure,
    _style_axis,
    point_draw_order,
)
from tsg.audit.plotting import DYNAMIC_GROUP_COLORS, DYNAMIC_GROUP_ORDER, REGIME_COLORS
from tsg.audit.publication_labels import REGIME_PUBLICATION_ORDER, regime_label

logger = logging.getLogger(__name__)

# Same marker encoding as Figure 2(a): stochastic, chaotic flows,
# discrete maps, structured non-chaotic or nonstationary dynamics.
_GROUP_MARKERS: dict[str, str] = {
    "stochastic": "o",
    "chaotic_flows": "^",
    "discrete_maps": "s",
    "structured_other": "D",
}
_GROUP_LABELS: dict[str, str] = {
    "stochastic": "Stochastic",
    "chaotic_flows": "Chaotic flows",
    "discrete_maps": "Discrete maps",
    "structured_other": "Structured",
}
# Regimes named in Section 4.1. Their clouds, and their 95% ellipses, sit
# inside the magnified window. Antipersistent fBm only clips the edge.
_FOCUS_REGIMES: tuple[str, ...] = (
    "brownian",
    "fbm_persistent",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "regime_switching",
)
# Equal-aspect windows locked to this cell. Panel (b) is the dashed
# rectangle on panel (a). Both spans match, so neither axis is stretched.
_PLANE_LIMITS: tuple[float, float, float, float] = (-8.09, 11.61, -11.17, 8.53)
_ZOOM_LIMITS: tuple[float, float, float, float] = (-7.89, -0.19, -4.39, 3.31)
_FRAME = "#6e6e6e"
_ZERO = "#d5d5d5"

_METRICS = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/metrics.json"
)
_FEATURES = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/data/features_clean.npz"
)
_SOURCE = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/data/source_cache.json"
)


@dataclass(frozen=True)
class FigureS1Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the class text width
        (192 mm paper, 13.7 mm margins, 164.6 mm of text) so a font size
        set here is the size printed by ``\\includegraphics[width=\\textwidth]``.
    pad_inches
        Outer padding passed to ``savefig``.
    dpi
        Raster fallback. Marks and ellipses stay vector.
    """

    width_in: float = 6.48
    height_in: float = 4.30
    pad_inches: float = 0.03
    dpi: int = 300


@dataclass(frozen=True)
class FigureS1Data:
    """Primary-cell PCA shared with manuscript Figure 2(a).

    Attributes
    ----------
    embedding
        One row per realization, with ``PC1``, ``PC2``, ``regime``, and
        ``group``.
    explained
        Fractions of variance on PC1 and PC2, in that order.
    silhouette_regimes
        Silhouette of the 12 regime labels on the standardized matrix.
    silhouette_macro
        Silhouette of the four macro-group labels on that same matrix.
    matrix_shape
        Shape of the sanitized descriptor matrix, including the label count.
    n_edge
        Antipersistent-fBm realizations that fall inside the magnified window.
    """

    embedding: pd.DataFrame
    explained: tuple[float, float]
    silhouette_regimes: float
    silhouette_macro: float
    matrix_shape: tuple[int, int]
    n_edge: int


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _require(path: Path) -> Path:
    resolved = _repo_root() / path
    if not resolved.is_file():
        raise FileNotFoundError(f"Figure S1 cache is missing: {resolved}")
    return resolved


def _check(condition: bool, message: str) -> None:
    """Raise ``AssertionError`` when a traceability check fails.

    Parameters
    ----------
    condition
        Requirement that must hold before the figure is written.
    message
        What failed, including the values that were compared.
    """
    if not condition:
        raise AssertionError(message)


def _percent_label(fraction: float) -> str:
    """Format a variance fraction as a one-decimal percentage string."""
    return f"{100.0 * fraction:.1f}"


def _regime_marker(regime: str) -> str:
    """Marker shape of the dynamic macro-group that contains ``regime``."""
    for group, members in DYNAMIC_GROUPS.items():
        if regime in members:
            return _GROUP_MARKERS[group]
    raise ValueError(f"Regime {regime!r} is outside the four macro-groups")


def _group_of(regime: str) -> str:
    """Return the macro-group id of one regime."""
    for group, members in DYNAMIC_GROUPS.items():
        if regime in members:
            return group
    raise ValueError(f"Regime {regime!r} is outside the four macro-groups")


def assert_figure_s1_traceability(data: FigureS1Data) -> None:
    """Check the matrix, the printed variances, and both Silhouettes.

    The 12-regime Silhouette must print as 0.25, matching Figure 2(a).
    The macro-group Silhouette is a different partition and must not print
    as that same value.

    Parameters
    ----------
    data
        Loaded primary-cell projection.

    Raises
    ------
    AssertionError
        If the shape, the one-decimal variances, or either Silhouette
        disagree with the primary cell.
    """
    _check(
        data.matrix_shape == (240, 105),
        f"Expected a 240×105 matrix, got {data.matrix_shape}",
    )
    _check(len(data.embedding) == 240, "Embedding does not have 240 realizations")
    pc1 = _percent_label(data.explained[0])
    pc2 = _percent_label(data.explained[1])
    _check(pc1 == "32.5", f"PC1 prints as {pc1}, not 32.5")
    _check(pc2 == "17.8", f"PC2 prints as {pc2}, not 17.8")
    regimes = f"{data.silhouette_regimes:.2f}"
    macro = f"{data.silhouette_macro:.2f}"
    _check(regimes == "0.25", f"12-regime Silhouette prints as {regimes}, not 0.25")
    _check(macro == "0.08", f"Macro-group Silhouette prints as {macro}, not 0.08")
    _check(macro != regimes, "Macro-group Silhouette must not reuse the 12-regime value")
    _check(
        0.070 <= data.silhouette_macro <= 0.085,
        f"Macro-group Silhouette {data.silhouette_macro:.4f} is outside the expected band",
    )


def _assert_windows(embedding: pd.DataFrame) -> int:
    """Require every score inside the full plane and the seven clouds inside the zoom.

    Returns
    -------
    int
        How many antipersistent-fBm scores fall inside the zoom.

    Raises
    ------
    AssertionError
        If a focus cloud leaves the window or a third regime enters it.
    """
    x_min, x_max, y_min, y_max = _PLANE_LIMITS
    x_values = embedding["PC1"].to_numpy(dtype=float)
    y_values = embedding["PC2"].to_numpy(dtype=float)
    _check(float(x_values.min()) > x_min, "A score falls left of the PC1 frame")
    _check(float(x_values.max()) < x_max, "A score falls right of the PC1 frame")
    _check(float(y_values.min()) > y_min, "A score falls below the PC2 frame")
    _check(float(y_values.max()) < y_max, "A score falls above the PC2 frame")
    z_x0, z_x1, z_y0, z_y1 = _ZOOM_LIMITS
    inside = embedding[
        embedding["PC1"].between(z_x0, z_x1) & embedding["PC2"].between(z_y0, z_y1)
    ]
    present = set(inside["regime"].astype(str))
    for regime in _FOCUS_REGIMES:
        block = embedding.loc[embedding["regime"] == regime]
        _check(len(block) == 20, f"{regime} does not have 20 realizations")
        _check(
            bool(block["PC1"].between(z_x0, z_x1).all())
            and bool(block["PC2"].between(z_y0, z_y1).all()),
            f"{regime} is not fully inside the magnified window",
        )
    extras = present - set(_FOCUS_REGIMES)
    _check(extras == {"fbm_antipersistent"}, f"Unexpected regimes in the zoom: {extras}")
    n_edge = int((inside["regime"] == "fbm_antipersistent").sum())
    _check(1 <= n_edge <= 6, f"Expected a few edge points, found {n_edge}")
    return n_edge


def load_figure_s1_data() -> FigureS1Data:
    """Load the primary-cell matrix and recompute the Figure 2(a) PCA.

    Returns
    -------
    FigureS1Data
        Embedding, variances, and the two Silhouette coefficients.

    Raises
    ------
    FileNotFoundError
        If the evaluation-cell cache is not on disk.
    AssertionError
        If the cell, the matrix, or the recomputed PCA disagree with Figure 2(a).
    """
    metrics_path = _require(_METRICS)
    features_path = _require(_FEATURES)
    source_path = _require(_SOURCE)
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    source = json.loads(source_path.read_text(encoding="utf-8"))
    config = payload["config"]
    _check(int(config["n_steps"]) == 1500, "Figure S1 metrics are not N=1500")
    _check(int(config["n_realizations"]) == 20, "Figure S1 metrics are not R=20")
    _check(int(config["seed"]) == 42, "Figure S1 metrics are not master seed 42")
    _check(int(source["n_steps"]) == 1500, "Source cache is not N=1500")
    _check(int(source["n_realizations"]) == 20, "Source cache is not R=20")
    _check(float(source["snr_db"]) == 20.0, "Source cache is not SNR=20 dB")
    _check(int(source["n_records"]) == 240, "Source cache does not have 240 records")
    loaded = load_features_npz(features_path)
    frame = pd.DataFrame(
        np.asarray(loaded["X"], dtype=float),
        columns=loaded["feature_names"],
    )
    target = pd.Series(loaded["y"], name="regime")
    _check(frame.shape == (240, 105), f"Expected a 240×105 matrix, got {frame.shape}")
    _check(set(target.astype(str)) == set(REGIME_PUBLICATION_ORDER), "Regime set drifted")
    audit = AuditConfig(
        n_steps=int(config["n_steps"]),
        n_realizations=int(config["n_realizations"]),
        seed=int(config["seed"]),
        regimes=tuple(config["regimes"]),
        n_folds=int(config["n_folds"]),
        critical_pairs=tuple(tuple(pair) for pair in config["critical_pairs"]),
    )
    geometry = analyze_geometry(frame, target, audit)
    cached_sil = float(payload["geometry"]["silhouette_global"])
    _check(
        abs(geometry.silhouette_global - cached_sil) <= 1e-8,
        "Recomputed 12-regime Silhouette does not match the cache",
    )
    cached_var = payload["geometry"]["explained_variance_ratio"]
    for index in (0, 1):
        _check(
            abs(geometry.explained_variance_ratio[index] - float(cached_var[index])) <= 1e-8,
            "Recomputed PCA variance does not match the cache",
        )
    standardized = StandardScaler().fit_transform(frame.to_numpy(dtype=float))
    groups = target.astype(str).map(_group_of)
    _check(set(groups) == set(DYNAMIC_GROUP_ORDER), "Macro-groups do not cover the panel")
    expected_counts = {"stochastic": 100, "chaotic_flows": 40, "discrete_maps": 60, "structured_other": 40}
    counted = {str(name): int(count) for name, count in groups.value_counts().items()}
    _check(counted == expected_counts, f"Macro-group counts drifted: {counted}")
    macro = float(
        silhouette_score(
            standardized,
            LabelEncoder().fit_transform(groups.to_numpy()),
            metric="euclidean",
        )
    )
    embedding = geometry.embedding.loc[:, ["PC1", "PC2", "regime"]].copy()
    embedding["regime"] = embedding["regime"].astype(str)
    embedding["group"] = embedding["regime"].map(_group_of)
    n_edge = _assert_windows(embedding)
    data = FigureS1Data(
        embedding=embedding,
        explained=(
            float(geometry.explained_variance_ratio[0]),
            float(geometry.explained_variance_ratio[1]),
        ),
        silhouette_regimes=float(geometry.silhouette_global),
        silhouette_macro=macro,
        matrix_shape=(int(frame.shape[0]), int(frame.shape[1])),
        n_edge=n_edge,
    )
    assert_figure_s1_traceability(data)
    logger.info(
        "Figure S1 cache: matrix=%sx%s PC1=%s%% PC2=%s%% "
        "silhouette_regimes=%.3f silhouette_macro=%.3f edge_points=%d",
        data.matrix_shape[0],
        data.matrix_shape[1],
        _percent_label(data.explained[0]),
        _percent_label(data.explained[1]),
        data.silhouette_regimes,
        data.silhouette_macro,
        data.n_edge,
    )
    return data


def _axis_label(component: str, fraction: float) -> str:
    """Axis title with the one-decimal variance used in Figure 2(a)."""
    return f"{component} ({_percent_label(fraction)}% var.)"


class ManuscriptFigureS1:
    """Two-panel macro-group projection and magnified overlap."""

    def __init__(
        self,
        data: FigureS1Data,
        style: FigureS1Style | None = None,
    ) -> None:
        self.data = data
        self.style = style or FigureS1Style()

    def build(self) -> Figure:
        """Return the figure with no global title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        style = self.style
        _apply_font()
        fig = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        ax_group, ax_zoom, legend_group, legend_zoom = self._add_axes(fig)
        self._draw_groups(ax_group)
        self._draw_zoom(ax_zoom)
        self._draw_group_legend(legend_group)
        self._draw_regime_legend(legend_zoom)
        fig.canvas.draw()
        self._add_panel_letters(fig, ax_group, ax_zoom)
        logger.info(
            "Built Figure S1 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the PDF after the numeric checks and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S1.pdf``.

        Returns
        -------
        pathlib.Path
            ``path`` after a successful write.
        """
        assert_figure_s1_traceability(self.data)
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

    def _add_axes(self, fig: Figure) -> tuple[Axes, Axes, Axes, Axes]:
        # Square data boxes. The gap holds the zoom ylabel and tick labels.
        # Legends hug the underside of the x-axis titles, one under each panel.
        side = 2.58
        left = 0.56
        gap = 0.66
        bottom = 1.46
        ax_group = fig.add_axes(self._rect(left, bottom, side, side))
        ax_zoom = fig.add_axes(self._rect(left + side + gap, bottom, side, side))
        legend_group = fig.add_axes(self._rect(left - 0.06, 0.02, side + 0.10, 1.02))
        legend_zoom = fig.add_axes(
            self._rect(left + side + gap - 0.10, 0.02, side + 0.22, 1.02)
        )
        legend_group.set_axis_off()
        legend_zoom.set_axis_off()
        return ax_group, ax_zoom, legend_group, legend_zoom

    def _draw_groups(self, axis: Axes) -> None:
        embedding = self.data.embedding
        self._draw_origin(axis)
        for group in ("stochastic", "discrete_maps", "chaotic_flows", "structured_other"):
            block = embedding.loc[embedding["group"] == group]
            _ellipse_95(
                axis,
                block["PC1"].to_numpy(dtype=float),
                block["PC2"].to_numpy(dtype=float),
                DYNAMIC_GROUP_COLORS[group],
                regime=group,
            )
        self._scatter_groups(axis, embedding)
        self._centroids(axis, embedding, by="group", size=58)
        axis.add_patch(
            Rectangle(
                (_ZOOM_LIMITS[0], _ZOOM_LIMITS[2]),
                _ZOOM_LIMITS[1] - _ZOOM_LIMITS[0],
                _ZOOM_LIMITS[3] - _ZOOM_LIMITS[2],
                fill=False,
                edgecolor=_FRAME,
                linewidth=0.8,
                linestyle=(0, (2.4, 1.15)),
                zorder=2.5,
            )
        )
        self._finish_plane(axis, _PLANE_LIMITS, (-5, 0, 5, 10), (-10, -5, 0, 5))
        self._draw_silhouette(axis)

    def _draw_zoom(self, axis: Axes) -> None:
        embedding = self.data.embedding
        window = embedding[
            embedding["PC1"].between(_ZOOM_LIMITS[0], _ZOOM_LIMITS[1])
            & embedding["PC2"].between(_ZOOM_LIMITS[2], _ZOOM_LIMITS[3])
        ]
        self._draw_origin(axis)
        for regime in _FOCUS_REGIMES:
            block = embedding.loc[embedding["regime"] == regime]
            _ellipse_95(
                axis,
                block["PC1"].to_numpy(dtype=float),
                block["PC2"].to_numpy(dtype=float),
                REGIME_COLORS[regime],
                regime=regime,
            )
        self._scatter_regimes(axis, window)
        focus = embedding.loc[embedding["regime"].isin(_FOCUS_REGIMES)]
        self._centroids(axis, focus, by="regime", size=58)
        self._finish_plane(axis, _ZOOM_LIMITS, (-7, -5, -3, -1), (-4, -2, 0, 2))

    def _draw_origin(self, axis: Axes) -> None:
        axis.axhline(0.0, color=_ZERO, lw=0.5, zorder=0)
        axis.axvline(0.0, color=_ZERO, lw=0.5, zorder=0)

    def _scatter_groups(self, axis: Axes, frame: pd.DataFrame) -> None:
        shuffled = frame.iloc[point_draw_order(len(frame))]
        for group, x_value, y_value in zip(
            shuffled["group"].astype(str),
            shuffled["PC1"].to_numpy(dtype=float),
            shuffled["PC2"].to_numpy(dtype=float),
            strict=True,
        ):
            axis.scatter(
                [float(x_value)],
                [float(y_value)],
                s=16,
                marker=_GROUP_MARKERS[group],
                c=DYNAMIC_GROUP_COLORS[group],
                alpha=0.72,
                linewidths=0.0,
                zorder=3,
            )

    def _scatter_regimes(self, axis: Axes, frame: pd.DataFrame) -> None:
        shuffled = frame.iloc[point_draw_order(len(frame))]
        for regime, x_value, y_value in zip(
            shuffled["regime"].astype(str),
            shuffled["PC1"].to_numpy(dtype=float),
            shuffled["PC2"].to_numpy(dtype=float),
            strict=True,
        ):
            axis.scatter(
                [float(x_value)],
                [float(y_value)],
                s=22,
                marker=_regime_marker(regime),
                c=REGIME_COLORS[regime],
                alpha=0.82,
                linewidths=0.0,
                zorder=3,
            )

    def _centroids(
        self,
        axis: Axes,
        frame: pd.DataFrame,
        *,
        by: str,
        size: float,
    ) -> None:
        """Draw one outlined marker at each group or regime mean."""
        order = DYNAMIC_GROUP_ORDER if by == "group" else REGIME_PUBLICATION_ORDER
        for key in order:
            block = frame.loc[frame[by] == key]
            if block.empty:
                continue
            if by == "group":
                color = DYNAMIC_GROUP_COLORS[key]
                marker = _GROUP_MARKERS[key]
            else:
                color = REGIME_COLORS[key]
                marker = _regime_marker(key)
            axis.scatter(
                [float(block["PC1"].mean())],
                [float(block["PC2"].mean())],
                s=size,
                marker=marker,
                c=color,
                edgecolors="#333333",
                linewidths=0.6,
                zorder=4,
            )

    def _finish_plane(
        self,
        axis: Axes,
        limits: tuple[float, float, float, float],
        x_ticks: tuple[int, ...],
        y_ticks: tuple[int, ...],
    ) -> None:
        pc1, pc2 = self.data.explained
        axis.set_xlim(limits[0], limits[1])
        axis.set_ylim(limits[2], limits[3])
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks(list(x_ticks))
        axis.set_yticks(list(y_ticks))
        axis.set_xlabel(_axis_label("PC1", pc1), fontsize=9, color=_INK)
        axis.set_ylabel(_axis_label("PC2", pc2), fontsize=9, color=_INK)
        _style_axis(axis)
        axis.tick_params(labelsize=8, pad=1.5)
        axis.set_axisbelow(True)

    def _draw_silhouette(self, axis: Axes) -> None:
        """Upper-left callout. That corner is empty on this cell."""
        value = f"{self.data.silhouette_macro:.2f}"
        axis.text(
            0.03,
            0.975,
            f"Macro-group\nSilhouette = {value}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            linespacing=1.15,
            color=_INK,
            fontfamily=_FONT,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#d0d0d0",
                "linewidth": 0.45,
                "alpha": 0.96,
            },
            zorder=8,
            clip_on=True,
        )

    def _draw_group_legend(self, axis: Axes) -> None:
        handles = [
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker=_GROUP_MARKERS[group],
                ms=6.2,
                mfc=DYNAMIC_GROUP_COLORS[group],
                mec="white",
                mew=0.3,
                label=_GROUP_LABELS[group],
            )
            for group in DYNAMIC_GROUP_ORDER
        ]
        axis.legend(
            handles=handles,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=8,
            title="Macro-group",
            title_fontsize=8,
            handlelength=1.1,
            handletextpad=0.35,
            columnspacing=0.85,
            labelspacing=0.35,
            borderaxespad=0.0,
            labelcolor=_INK,
        )

    def _draw_regime_legend(self, axis: Axes) -> None:
        shown = list(_FOCUS_REGIMES)
        # The edge cloud is part of the window, so its marker is listed too.
        if self.data.n_edge:
            shown = ["fbm_antipersistent", *shown]
        handles = [
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker=_regime_marker(regime),
                ms=5.6,
                mfc=REGIME_COLORS[regime],
                mec="white",
                mew=0.3,
                label=regime_label(regime),
            )
            for regime in REGIME_PUBLICATION_ORDER
            if regime in shown
        ]
        axis.legend(
            handles=handles,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=8,
            title="Regime in (b)",
            title_fontsize=8,
            handlelength=1.05,
            handletextpad=0.32,
            columnspacing=0.70,
            labelspacing=0.28,
            borderaxespad=0.0,
            labelcolor=_INK,
        )

    def _add_panel_letters(self, fig: Figure, ax_group: Axes, ax_zoom: Axes) -> None:
        for letter, axis in (("(a)", ax_group), ("(b)", ax_zoom)):
            fig.text(
                axis.get_position().x0 - 0.012,
                axis.get_position().y1 + 0.016,
                letter,
                fontsize=10,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=_INK,
                fontfamily=_FONT,
            )
