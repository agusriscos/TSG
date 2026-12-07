"""Supplementary Figure S7: mean standardized regime fingerprint.

Each of the 105 active descriptors is standardized across the
``n = 240`` trajectories of the primary cell and then averaged over the
``R = 20`` realizations of each regime. The divisor is ``n`` (population
standard deviation), the same zero-mean, unit-variance standardization
used for the principal-component geometry in main-text Section 3.1.
This is not the z-score of the 12 regime means.

The heatmap is truncated to ``[-2, 2]`` on ``RdBu_r``. Values outside
that interval stay in the matrix and are marked by triangular color-bar
tips. Row order is main-text Table 1. Column order is family, method,
then Table 3, with no macro-group rules added between regimes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from tsg.audit.artifacts import load_features_npz
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    REGIME_PUBLICATION_ORDER,
    family_label,
    feature_blocks,
    method_label,
    ordered_feature_names,
    regime_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FAMILY_LINE = "#111111"
_METHOD_LINE = "#333333"
_Z_LIM = 2.0
_CMAP = "RdBu_r"
_FEATURES = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/data/features_clean.npz"
)
# Active columns on the primary cell, left to right.
_COLUMN_COUNTS: tuple[tuple[str, str, int], ...] = (
    ("visibility", "NVG", 12),
    ("visibility", "HVG", 12),
    ("proximity", "RN", 14),
    ("proximity", "kNN", 14),
    ("transition", "STN", 13),
    ("transition", "OPN", 13),
    ("similarity", "Correlation", 13),
    ("similarity", "Segment", 14),
)


@dataclass(frozen=True)
class FigureS7Style:
    """Single-column canvas for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches before ``bbox_inches='tight'``.
    pad_inches
        Outer padding of ``savefig``. Kept at 0.14 so the rotated
        color-bar label is not cropped by the media box.
    dpi
        Raster resolution of the heatmap. Text, rules, and the color-bar
        ticks stay vector.
    """

    width_in: float = 6.58
    height_in: float = 4.10
    pad_inches: float = 0.14
    dpi: int = 300
    left_in: float = 1.16
    heat_w_in: float = 4.71
    cbar_gap_in: float = 0.07
    cbar_w_in: float = 0.12
    right_room_in: float = 0.52
    top_in: float = 0.03
    family_h_in: float = 0.42
    family_gap_in: float = 0.16
    heat_h_in: float = 2.98
    method_gap_in: float = 0.17
    method_h_in: float = 0.30
    bottom_in: float = 0.04

    def __post_init__(self) -> None:
        width = (
            self.left_in
            + self.heat_w_in
            + self.cbar_gap_in
            + self.cbar_w_in
            + self.right_room_in
        )
        height = (
            self.top_in
            + self.family_h_in
            + self.family_gap_in
            + self.heat_h_in
            + self.method_gap_in
            + self.method_h_in
            + self.bottom_in
        )
        if abs(width - self.width_in) > 1e-9:
            raise ValueError(f"horizontal pieces sum to {width:.3f}, not {self.width_in}")
        if abs(height - self.height_in) > 1e-9:
            raise ValueError(f"vertical pieces sum to {height:.3f}, not {self.height_in}")
        if self.pad_inches < 0.14:
            raise ValueError("pad_inches must stay at least 0.14 so the color bar is not cropped")


@dataclass(frozen=True)
class FigureS7Data:
    """Primary-cell mean z-score profile behind Figure S7.

    Attributes
    ----------
    profile
        Regime-by-descriptor means. Index is Table 1 order. Columns are
        the 105 active descriptors in family, method, and Table 3 order.
    z_min, z_max
        Observed minimum and maximum of ``profile``.
    n_trajectories
        Rows of the sanitized matrix (``n = 240``).
    realizations
        Realizations averaged inside each regime (``R = 20``).
    """

    profile: pd.DataFrame
    z_min: float
    z_max: float
    n_trajectories: int
    realizations: int

    @property
    def blocks(self) -> list[tuple[str, str, int, int]]:
        """``(family, method, start, end)`` spans over the columns."""
        return feature_blocks(list(self.profile.columns))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_features_path() -> Path:
    """Return the sanitized primary-cell matrix used by Figure S7."""
    return _repo_root() / _FEATURES


def format_z(value: float) -> str:
    """Format a mean z-score to three decimals, half away from zero."""
    quantized = Decimal(f"{value:.10f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{quantized:.3f}"


def colorbar_extend(z_min: float, z_max: float) -> str:
    """Return the Matplotlib ``extend`` token for a scale truncated at ±2."""
    below = z_min < -_Z_LIM
    above = z_max > _Z_LIM
    if below and above:
        return "both"
    if below:
        return "min"
    if above:
        return "max"
    return "neither"


def _population_zscores(values: np.ndarray) -> np.ndarray:
    """Standardize columns to zero mean and unit population variance.

    The divisor is ``n``, matching :class:`sklearn.preprocessing.StandardScaler`
    and the standardized matrix of main-text Section 3.1.
    """
    if values.ndim != 2:
        raise ValueError("expected a trajectory-by-descriptor matrix")
    center = values.mean(axis=0)
    variance = np.mean((values - center) ** 2, axis=0)
    if np.any(variance <= 0.0):
        raise ValueError("an active descriptor has zero population variance")
    return (values - center) / np.sqrt(variance)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_figure_s7_data(features_path: Path | None = None) -> FigureS7Data:
    """Load the primary cell and build the 12 × 105 mean z-score profile.

    Parameters
    ----------
    features_path
        Sanitized ``features_clean.npz``. Defaults to the N = 1500,
        SNR = 20 dB evaluation cell.

    Returns
    -------
    FigureS7Data
        Regime means of the trajectory-level z-scores.

    Raises
    ------
    FileNotFoundError
        If the cache is not on disk.
    ValueError
        If the matrix is not the 240 × 105 primary cell, or if a regime
        does not have 20 realizations.
    """
    path = default_features_path() if features_path is None else Path(features_path)
    if not path.is_file():
        raise FileNotFoundError(f"Figure S7 cache is missing: {path}")
    loaded = load_features_npz(path)
    values = np.asarray(loaded["X"], dtype=float)
    names = [str(name) for name in loaded["feature_names"]]
    regimes = np.asarray(loaded["y"], dtype=object)
    _check(values.shape == (240, 105), f"expected a 240×105 matrix, got {values.shape}")
    _check(len(names) == 105, "feature names do not match the 105 active columns")
    _check(np.isfinite(values).all(), "the sanitized matrix contains a non-finite value")
    n_steps = np.asarray(loaded["n_steps"])
    snr = np.asarray(loaded["snr_db"], dtype=float)
    kind = [str(item) for item in loaded["transform_or_kind"]]
    _check(np.all(n_steps == 1500), "Figure S7 matrix is not the N=1500 cell")
    _check(np.all(snr == 20.0), "Figure S7 matrix is not the SNR=20 dB cell")
    _check(set(kind) == {"original"}, "Figure S7 matrix is not limited to original trajectories")

    ordered = ordered_feature_names(names)
    _check(len(ordered) == 105, "ordering dropped or duplicated an active descriptor")
    columns = values[:, [names.index(name) for name in ordered]]
    scaled = _population_zscores(columns)

    rows: list[np.ndarray] = []
    for regime in REGIME_PUBLICATION_ORDER:
        mask = regimes == regime
        count = int(mask.sum())
        _check(count == 20, f"{regime} has {count} realizations, not 20")
        rows.append(scaled[mask].mean(axis=0))
    profile = pd.DataFrame(np.vstack(rows), index=list(REGIME_PUBLICATION_ORDER), columns=ordered)
    blocks = feature_blocks(list(profile.columns))
    observed = [(block[0], block[1], block[3] - block[2]) for block in blocks]
    expected = [(family, method, count) for family, method, count in _COLUMN_COUNTS]
    _check(observed == expected, f"column blocks {observed} do not match the primary cell")

    z_min = float(profile.to_numpy().min())
    z_max = float(profile.to_numpy().max())
    logger.info(
        "Figure S7 mean z-scores span [%s, %s] on a %s matrix",
        format_z(z_min),
        format_z(z_max),
        profile.shape,
    )
    return FigureS7Data(
        profile=profile,
        z_min=z_min,
        z_max=z_max,
        n_trajectories=int(values.shape[0]),
        realizations=20,
    )


def _apply_style() -> None:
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
    plt.rcParams["axes.linewidth"] = 0.6


def _rect(
    style: FigureS7Style,
    x_in: float,
    y_in: float,
    w_in: float,
    h_in: float,
) -> tuple[float, float, float, float]:
    return (
        x_in / style.width_in,
        y_in / style.height_in,
        w_in / style.width_in,
        h_in / style.height_in,
    )


class ManuscriptFigureS7:
    """Mean z-score fingerprint for supplementary Figure S7."""

    def __init__(
        self,
        data: FigureS7Data | None = None,
        style: FigureS7Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure_s7_data()
        self.style = style if style is not None else FigureS7Style()

    def build(self) -> Figure:
        """Return the figure with no general title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        _apply_style()
        style = self.style
        figure = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        figure.patch.set_facecolor("white")
        family_axis, heat, method_axis, colorbar_axis = self._add_axes(figure)
        image = self._draw_heatmap(heat)
        self._draw_rules(heat)
        self._draw_families(family_axis, heat)
        self._draw_methods(method_axis, heat)
        colorbar = figure.colorbar(
            image,
            cax=colorbar_axis,
            extend=colorbar_extend(self.data.z_min, self.data.z_max),
            extendfrac=0.035,
        )
        self._style_colorbar(colorbar)
        logger.info(
            "Built Figure S7 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return figure

    def save(self, path: Path) -> Path:
        """Write the PDF and close the figure.

        The heatmap is rasterized at ``style.dpi``. Text, rules, and the
        color-bar ticks stay vector. ``pad_inches`` keeps the rotated
        ``Mean z-score`` label off the media-box edge.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S7.pdf``.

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

    def _add_axes(self, figure: Figure) -> tuple[Axes, Axes, Axes, Axes]:
        style = self.style
        heat_bottom = style.bottom_in + style.method_h_in + style.method_gap_in
        family_bottom = heat_bottom + style.heat_h_in + style.family_gap_in
        family_axis = figure.add_axes(
            _rect(style, style.left_in, family_bottom, style.heat_w_in, style.family_h_in)
        )
        heat = figure.add_axes(
            _rect(style, style.left_in, heat_bottom, style.heat_w_in, style.heat_h_in)
        )
        method_axis = figure.add_axes(
            _rect(style, style.left_in, style.bottom_in, style.heat_w_in, style.method_h_in)
        )
        colorbar_axis = figure.add_axes(
            _rect(
                style,
                style.left_in + style.heat_w_in + style.cbar_gap_in,
                heat_bottom,
                style.cbar_w_in,
                style.heat_h_in,
            )
        )
        for axis in (family_axis, method_axis):
            axis.set_axis_off()
            axis.set_xlim(-0.5, self.data.profile.shape[1] - 0.5)
            axis.set_ylim(0.0, 1.0)
        return family_axis, heat, method_axis, colorbar_axis

    def _draw_heatmap(self, axis: Axes) -> AxesImage:
        profile = self.data.profile
        image = axis.imshow(
            profile.to_numpy(dtype=float),
            aspect="auto",
            cmap=_CMAP,
            vmin=-_Z_LIM,
            vmax=_Z_LIM,
            interpolation="nearest",
            rasterized=True,
            origin="upper",
            zorder=1,
        )
        axis.set_yticks(range(profile.shape[0]))
        axis.set_yticklabels(
            [regime_label(str(name)) for name in profile.index],
            fontsize=8.0,
            fontfamily=_FONT,
            color=_INK,
        )
        axis.set_xticks([])
        axis.tick_params(axis="y", length=0, pad=3, labelsize=8.0, colors=_INK)
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
        for tick in axis.get_yticklabels():
            tick.set_fontfamily(_FONT)
            tick.set_clip_on(False)
        axis.set_xlim(-0.5, profile.shape[1] - 0.5)
        for spine in axis.spines.values():
            spine.set_color(_INK)
            spine.set_linewidth(0.6)
        axis.set_title("")
        return image

    def _draw_rules(self, axis: Axes) -> None:
        blocks = self.data.blocks
        for index, block in enumerate(blocks[:-1]):
            edge = block[3] - 0.5
            family_break = blocks[index + 1][0] != block[0]
            if family_break:
                axis.axvline(
                    edge,
                    color=_FAMILY_LINE,
                    lw=1.9,
                    linestyle="solid",
                    solid_capstyle="butt",
                    zorder=5,
                )
            else:
                axis.axvline(
                    edge,
                    color=_METHOD_LINE,
                    lw=0.9,
                    linestyle=(0, (1.7, 1.15)),
                    solid_capstyle="butt",
                    zorder=4,
                )

    def _draw_families(self, axis: Axes, heat: Axes) -> None:
        axis.set_xlim(heat.get_xlim())
        spans: list[tuple[str, int, int]] = []
        for family, _method, start, end in self.data.blocks:
            if spans and spans[-1][0] == family:
                spans[-1] = (family, spans[-1][1], end)
            else:
                spans.append((family, start, end))
        for family, start, end in spans:
            color = FAMILY_COLORS[family]
            x0 = start - 0.5
            x1 = end - 0.5
            axis.plot(
                [x0, x0, x1, x1],
                [0.02, 0.34, 0.34, 0.02],
                color=color,
                lw=1.15,
                solid_capstyle="butt",
                clip_on=False,
            )
            axis.text(
                (x0 + x1) / 2.0,
                0.40,
                family_label(family),
                ha="center",
                va="bottom",
                fontsize=9.0,
                color=color,
                fontfamily=_FONT,
                clip_on=False,
            )

    def _draw_methods(self, axis: Axes, heat: Axes) -> None:
        axis.set_xlim(heat.get_xlim())
        for _family, method, start, end in self.data.blocks:
            axis.text(
                (start + end - 1) / 2.0,
                0.98,
                method_label(method),
                ha="center",
                va="top",
                fontsize=8.0,
                color=_INK,
                fontfamily=_FONT,
                clip_on=False,
            )

    def _style_colorbar(self, colorbar: Colorbar) -> None:
        colorbar.set_ticks([-2, -1, 0, 1, 2])
        colorbar.set_ticklabels(["\u22122", "\u22121", "0", "1", "2"])
        colorbar.set_label("Mean z-score", fontsize=8.0, labelpad=5, color=_INK)
        label = colorbar.ax.yaxis.label
        label.set_fontfamily(_FONT)
        label.set_fontsize(8.0)
        label.set_clip_on(False)
        colorbar.ax.tick_params(
            labelsize=8.0,
            length=2.4,
            width=0.45,
            colors=_INK,
            pad=1.5,
        )
        for tick in colorbar.ax.get_yticklabels():
            tick.set_fontfamily(_FONT)
            tick.set_clip_on(False)
        colorbar.outline.set_linewidth(0.5)
        colorbar.outline.set_edgecolor(_INK)
        colorbar.solids.set_rasterized(True)
        colorbar.solids.set_edgecolor("face")
        # Triangular tips are drawn outside the color-bar axes. Keep them.
        colorbar.ax.set_clip_on(False)
