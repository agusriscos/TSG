"""Manuscript Figure 7: method-resolved invariance under six perturbations.

The matrix is the RQ4 display cited in Section 4.4. Each cell pairs the
median normalized descriptor drift with the out-of-distribution Random
Forest :math:`\\Delta` Macro-F1. Cell color encodes that :math:`\\Delta`
Macro-F1 on :math:`[-0.9, 0.0]`. Values are read from the cached
invariance tables of the clean :math:`N=1500` audit. This module does not
recompute graphs, descriptors, or classifiers.

Row order follows Table 2 via :mod:`tsg.audit.publication_labels`: the
eight base methods grouped by family, then the full 105-descriptor matrix.
Column order is Table S6. Family colors are the Fig. S7 palette in
:data:`tsg.audit.plotting.FAMILY_COLORS`, with near-black for the full matrix.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colorbar import Colorbar
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    FAMILY_BASE_METHODS,
    FAMILY_PUBLICATION_ORDER,
    family_label,
    method_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_RF = "random_forest"
_MINUS = "\u2212"

# Section 4.4 and the Figure 7 caption fix the color scale.
DELTA_VMIN = -0.9
DELTA_VMAX = 0.0

# Table S6 order, with the column names used in Section 4.4 and Table S3.
TRANSFORM_ORDER: tuple[str, ...] = (
    "affine",
    "monotone",
    "outliers",
    "quantize",
    "downsample",
    "snr_10",
)
TRANSFORM_LABELS: dict[str, str] = {
    "affine": "Affine\nscaling",
    "monotone": "Monotone\nwarp",
    "outliers": "Impulsive\noutliers",
    "quantize": "Quantization\n",
    "downsample": "Decimation\n+ interp.",
    "snr_10": "10 dB\nnoise",
}

_STABILITY_BY_METHOD = "b4_inv_stability_matrix_by_method.csv"
_DELTA_BY_METHOD = "b4_inv_delta_f1_by_method.csv"
_STABILITY_BY_FAMILY = "b4_inv_stability_matrix.csv"
_DELTA_BY_FAMILY = "b4_inv_delta_f1.csv"
_FULL_FEATURES = Decimal("105")


def _loss_cmap() -> LinearSegmentedColormap:
    """Sequential cream-to-crimson map, light at no loss and dark at −0.9.

    The light end is sampled slightly inside ``YlOrRd`` so a column of exact
    zeros stays visibly tinted on a white page. Lightness falls as the
    out-of-distribution loss grows, so a grayscale copy keeps the same order.
    """
    base = plt.get_cmap("YlOrRd")
    sample = base(np.linspace(0.05, 1.0, 256))
    return LinearSegmentedColormap.from_list("rq4_delta_f1", sample[::-1])


OOD_CMAP = _loss_cmap()


def default_tables_dir() -> Path:
    """Return the N=1500 paper-bundle table directory."""
    return (
        Path(__file__).resolve().parents[3]
        / "outputs"
        / "n1500_snr20_bundle"
        / "paper_bundle"
        / "tables"
    )


def format_three(token: str) -> str:
    """Round a cached decimal to three places, half away from zero.

    Parameters
    ----------
    token
        Decimal text as stored in the CSV, not a binary float.

    Returns
    -------
    str
        Three-decimal text. Negatives use U+2212. Zero is ``0.000``.
    """
    value = Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if value == 0:
        return "0.000"
    return f"{value:.3f}".replace("-", _MINUS)


def text_color_on_rgba(rgba: tuple[float, ...]) -> str:
    """Choose black or white by WCAG contrast against ``rgba``.

    Parameters
    ----------
    rgba
        Matplotlib RGBA tuple. The alpha channel is ignored.

    Returns
    -------
    str
        ``#222222`` or ``white``, whichever has the higher contrast.
    """
    luminance = _relative_luminance(rgba[:3])
    contrast_black = (luminance + 0.05) / 0.05
    contrast_white = 1.05 / (luminance + 0.05)
    if contrast_white > contrast_black:
        return "white"
    return _INK


def annotation_color(delta: float) -> str:
    """Ink color for a cell whose background encodes ``delta``."""
    rgba = OOD_CMAP(_delta_unit(delta))
    return text_color_on_rgba(tuple(float(channel) for channel in rgba))


def row_order() -> tuple[str, ...]:
    """Eight base methods in Table 2 family order, then ``full``."""
    methods = tuple(
        method
        for family in FAMILY_PUBLICATION_ORDER
        for method in FAMILY_BASE_METHODS[family]
    )
    return methods + ("full",)


def row_label(method: str, feature_count: str) -> str:
    """Publication name of a matrix row, including the full-matrix width."""
    if method == "full":
        return f"Full ({int(Decimal(feature_count))})"
    return method_label(method)


def method_color(method: str) -> str:
    """Fig. S7 family color, or near-black for the full matrix."""
    if method == "full":
        return _FULL
    return FAMILY_COLORS[family_of(method)]


def family_of(method: str) -> str:
    """Return the Table 2 family id of a base method."""
    for family in FAMILY_PUBLICATION_ORDER:
        if method in FAMILY_BASE_METHODS[family]:
            return family
    raise KeyError(method)


def cell_text(drift: str, delta: str) -> str:
    """Two-line annotation: drift above :math:`\\Delta` Macro-F1."""
    return f"{format_three(drift)}\n{format_three(delta)}"


@dataclass(frozen=True)
class Figure7Style:
    """Canvas for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` is just inside the class text
        width so ``pad_inches`` does not force the included PDF to shrink.
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Resolution of the rasterized heatmap. Text and the colorbar ticks
        stay vector.
    """

    width_in: float = 7.04
    height_in: float = 4.58
    pad_inches: float = 0.06
    dpi: int = 300
    left_in: float = 0.02
    names_w_in: float = 1.74
    names_gap_in: float = 0.02
    heat_w_in: float = 4.44
    cbar_gap_in: float = 0.10
    cbar_w_in: float = 0.14
    bottom_in: float = 0.50
    heat_h_in: float = 3.68


@dataclass(frozen=True)
class InvarianceCell:
    """One method–perturbation pair from the cached RQ4 tables.

    Tokens keep the CSV decimal text so the printed rounding does not pass
    through a binary float.
    """

    method: str
    transform: str
    drift: str
    delta_f1: str

    @property
    def drift_value(self) -> float:
        """Median normalized drift as a float, for tests."""
        return float(self.drift)

    @property
    def delta_value(self) -> float:
        """Random Forest :math:`\\Delta` Macro-F1 as a float."""
        return float(self.delta_f1)

    def annotation(self) -> str:
        """Two-line text drawn in the cell."""
        return cell_text(self.drift, self.delta_f1)


@dataclass(frozen=True)
class Figure7Data:
    """Cached RQ4 cells behind Figure 7."""

    cells: tuple[InvarianceCell, ...]
    full_feature_count: str

    def cell(self, method: str, transform: str) -> InvarianceCell:
        """Return the unique cell for ``method`` and ``transform``."""
        matches = [
            row
            for row in self.cells
            if row.method == method and row.transform == transform
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one cell for {method}/{transform}, found {len(matches)}")
        return matches[0]


def _relative_luminance(rgb: tuple[float, ...]) -> float:
    """WCAG relative luminance of an sRGB triple in 0–1."""

    def _linear(channel: float) -> float:
        if channel <= 0.04045:
            return channel / 12.92
        return ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (_linear(float(channel)) for channel in rgb[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _delta_unit(delta: float) -> float:
    """Map a :math:`\\Delta` Macro-F1 onto the unit interval of the color scale."""
    span = DELTA_VMAX - DELTA_VMIN
    return (float(delta) - DELTA_VMIN) / span


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source.name} is missing columns {missing}")


def _assert_delta_identity(clean: str, perturbed: str, delta: str, where: str) -> None:
    gap = abs(Decimal(perturbed) - Decimal(clean) - Decimal(delta))
    if gap > Decimal("0.000001"):
        raise ValueError(f"{where} delta_f1 is not f1_perturbed - f1_clean (gap {gap})")


def _index_frame(
    frame: pd.DataFrame,
    key_fields: tuple[str, ...],
    source: Path,
) -> dict[tuple[str, ...], dict[str, str]]:
    indexed: dict[tuple[str, ...], dict[str, str]] = {}
    for record in frame.to_dict(orient="records"):
        key = tuple(str(record[field]).strip() for field in key_fields)
        if key in indexed:
            raise ValueError(f"duplicate {key} in {source.name}")
        indexed[key] = {column: str(record[column]).strip() for column in frame.columns}
    return indexed


def _family_spans() -> tuple[tuple[str, int, int], ...]:
    """``(family, first_row, last_row)`` in the displayed matrix."""
    spans: list[tuple[str, int, int]] = []
    start = 0
    for family in FAMILY_PUBLICATION_ORDER:
        count = len(FAMILY_BASE_METHODS[family])
        spans.append((family, start, start + count - 1))
        start += count
    return tuple(spans)


def _brace_points(x_tip: float, x_hook: float, y_lo: float, y_hi: float) -> np.ndarray:
    """Points of a vertical curly brace.

    The tip sits at ``x_tip`` on the midline and the hooks end at ``x_hook``.
    ``y_lo < y_hi``.
    """
    span = y_hi - y_lo
    hook = min(0.26, 0.16 * span)
    mid = 0.5 * (y_lo + y_hi)
    spine = x_hook + 0.58 * (x_tip - x_hook)

    def _curve(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        t = np.linspace(0.0, 1.0, 24)
        ease = 0.5 - 0.5 * np.cos(np.pi * t)
        return np.column_stack((x0 + (x1 - x0) * ease, y0 + (y1 - y0) * t))

    parts = (
        _curve(x_hook, y_hi, spine, y_hi - hook),
        _curve(spine, y_hi - hook, spine, mid + hook),
        _curve(spine, mid + hook, x_tip, mid),
        _curve(x_tip, mid, spine, mid - hook),
        _curve(spine, mid - hook, spine, y_lo + hook),
        _curve(spine, y_lo + hook, x_hook, y_lo),
    )
    return np.vstack(parts)


def load_figure7_data(tables_dir: Path | None = None) -> Figure7Data:
    """Load the cached RQ4 drift and Random Forest :math:`\\Delta` Macro-F1.

    Parameters
    ----------
    tables_dir
        Directory that holds the ``b4_inv_*.csv`` exports. Defaults to the
        N=1500 paper bundle.

    Returns
    -------
    Figure7Data
        One cell per base method and per perturbation, plus the full matrix.

    Raises
    ------
    ValueError
        If a required column, cell, or the 105-feature full matrix is absent,
        or if ``delta_f1`` disagrees with the stored F1 pair.
    """
    directory = default_tables_dir() if tables_dir is None else Path(tables_dir)
    stability_path = directory / _STABILITY_BY_METHOD
    delta_path = directory / _DELTA_BY_METHOD
    family_stability_path = directory / _STABILITY_BY_FAMILY
    family_delta_path = directory / _DELTA_BY_FAMILY
    stability = pd.read_csv(stability_path, dtype=str)
    delta = pd.read_csv(delta_path, dtype=str)
    family_stability = pd.read_csv(family_stability_path, dtype=str)
    family_delta = pd.read_csv(family_delta_path, dtype=str)
    _require_columns(
        stability,
        ("method", "family", "transform", "normalized_error_median", "n_features"),
        stability_path,
    )
    _require_columns(
        delta,
        ("method", "family", "transform", "model", "f1_clean", "f1_perturbed", "delta_f1"),
        delta_path,
    )
    _require_columns(
        family_stability,
        ("family", "transform", "normalized_error_median", "n_features"),
        family_stability_path,
    )
    _require_columns(
        family_delta,
        ("family", "transform", "model", "f1_clean", "f1_perturbed", "delta_f1"),
        family_delta_path,
    )
    drift_index = _index_frame(stability, ("method", "transform"), stability_path)
    rf_delta = delta.loc[delta["model"].str.strip() == _RF].copy()
    delta_index = _index_frame(rf_delta, ("method", "transform"), delta_path)
    family_drift = _index_frame(
        family_stability,
        ("family", "transform"),
        family_stability_path,
    )
    family_rf = family_delta.loc[family_delta["model"].str.strip() == _RF].copy()
    family_delta_index = _index_frame(
        family_rf,
        ("family", "transform"),
        family_delta_path,
    )

    cells: list[InvarianceCell] = []
    for method in row_order():
        for transform in TRANSFORM_ORDER:
            if method == "full":
                drift_row = family_drift.get(("full", transform))
                delta_row = family_delta_index.get(("full", transform))
                where = f"full/{transform}"
            else:
                drift_row = drift_index.get((method, transform))
                delta_row = delta_index.get((method, transform))
                where = f"{method}/{transform}"
            if drift_row is None or delta_row is None:
                raise ValueError(f"missing cached RQ4 cell {where}")
            _assert_delta_identity(
                delta_row["f1_clean"],
                delta_row["f1_perturbed"],
                delta_row["delta_f1"],
                where,
            )
            cells.append(
                InvarianceCell(
                    method=method,
                    transform=transform,
                    drift=drift_row["normalized_error_median"],
                    delta_f1=delta_row["delta_f1"],
                )
            )
    full_affine = family_drift.get(("full", "affine"))
    if full_affine is None:
        raise ValueError("missing full/affine feature count")
    feature_count = Decimal(full_affine["n_features"])
    if feature_count != _FULL_FEATURES:
        raise ValueError(f"full matrix width is {feature_count}, expected 105")
    logger.info(
        "Loaded Figure 7 invariance matrix: %d methods x %d perturbations",
        len(row_order()),
        len(TRANSFORM_ORDER),
    )
    return Figure7Data(cells=tuple(cells), full_feature_count=str(int(feature_count)))


class InvarianceMatrixFigure:
    """Single-panel Figure 7 for the method-resolved invariance matrix.

    Parameters
    ----------
    data
        Cached tables. Loaded from the evaluation-cell bundle when omitted.
    style
        Canvas size and PDF padding.
    """

    def __init__(
        self,
        data: Figure7Data | None = None,
        style: Figure7Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure7_data()
        self.style = style if style is not None else Figure7Style()

    def build(self) -> Figure:
        """Return the figure with no global title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        self._apply_style()
        style = self.style
        figure = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        figure.patch.set_facecolor("white")
        names, heat, colorbar_ax = self._add_axes(figure)
        image = self._draw_heatmap(heat)
        self._draw_labels(names)
        self._draw_braces(names)
        self._draw_column_labels(heat)
        self._draw_key(figure)
        colorbar = figure.colorbar(image, cax=colorbar_ax)
        self._style_colorbar(colorbar)
        logger.info(
            "Built Figure 7 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return figure

    def save(self, path: Path) -> Path:
        """Write the PDF and close the figure.

        The heatmap is rasterized at ``style.dpi``. Text, braces, and the
        colorbar ticks stay vector. ``pad_inches`` keeps the colorbar label
        off the media-box edge.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_7.pdf``.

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

    def _add_axes(self, figure: Figure) -> tuple[plt.Axes, plt.Axes, plt.Axes]:
        style = self.style
        names_left = style.left_in
        heat_left = names_left + style.names_w_in + style.names_gap_in
        colorbar_left = heat_left + style.heat_w_in + style.cbar_gap_in
        colorbar_right = colorbar_left + style.cbar_w_in
        label_room = style.width_in - colorbar_right
        if label_room < 0.52:
            raise ValueError(
                f"colorbar label room is {label_room:.2f} in; need at least 0.52 in"
            )
        names = figure.add_axes(
            self._rect(names_left, style.bottom_in, style.names_w_in, style.heat_h_in)
        )
        heat = figure.add_axes(
            self._rect(heat_left, style.bottom_in, style.heat_w_in, style.heat_h_in)
        )
        colorbar_ax = figure.add_axes(
            self._rect(colorbar_left, style.bottom_in, style.cbar_w_in, style.heat_h_in)
        )
        return names, heat, colorbar_ax

    def _rect(
        self,
        left_in: float,
        bottom_in: float,
        width_in: float,
        height_in: float,
    ) -> tuple[float, float, float, float]:
        style = self.style
        return (
            left_in / style.width_in,
            bottom_in / style.height_in,
            width_in / style.width_in,
            height_in / style.height_in,
        )

    def _draw_heatmap(self, axis: plt.Axes) -> plt.AxesImage:
        rows = row_order()
        matrix = np.array(
            [
                [self.data.cell(method, transform).delta_value for transform in TRANSFORM_ORDER]
                for method in rows
            ],
            dtype=float,
        )
        image = axis.imshow(
            matrix,
            cmap=OOD_CMAP,
            vmin=DELTA_VMIN,
            vmax=DELTA_VMAX,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            zorder=1,
        )
        image.set_rasterized(True)
        n_rows = len(rows)
        n_cols = len(TRANSFORM_ORDER)
        axis.set_xlim(-0.5, n_cols - 0.5)
        # Inverted y: row 0 (NVG) is the top of the matrix.
        axis.set_ylim(n_rows - 0.5, -0.5)
        axis.set_autoscale_on(False)
        axis.set_xticks([])
        axis.set_yticks([])
        self._draw_grid(axis, n_rows, n_cols)
        for row, method in enumerate(rows):
            for column, transform in enumerate(TRANSFORM_ORDER):
                cell = self.data.cell(method, transform)
                axis.text(
                    column,
                    row,
                    cell.annotation(),
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color=annotation_color(cell.delta_value),
                    linespacing=1.08,
                    zorder=4,
                    clip_on=True,
                )
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.7)
            spine.set_zorder(5)
        return image

    def _draw_grid(self, axis: plt.Axes, n_rows: int, n_cols: int) -> None:
        boundaries = {last + 0.5 for _, _, last in _family_spans()}
        for edge in range(1, n_cols):
            axis.plot(
                [edge - 0.5, edge - 0.5],
                [-0.5, n_rows - 0.5],
                color="white",
                lw=0.8,
                zorder=2,
                solid_capstyle="butt",
            )
        for edge in range(1, n_rows):
            y = edge - 0.5
            if y in boundaries:
                continue
            axis.plot(
                [-0.5, n_cols - 0.5],
                [y, y],
                color="white",
                lw=0.8,
                zorder=2,
                solid_capstyle="butt",
            )
        for y in sorted(boundaries):
            axis.plot(
                [-0.5, n_cols - 0.5],
                [y, y],
                color=_INK,
                lw=1.05,
                zorder=3,
                solid_capstyle="butt",
            )

    def _draw_labels(self, axis: plt.Axes) -> None:
        n_rows = len(row_order())
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(n_rows - 0.5, -0.5)
        axis.set_autoscale_on(False)
        axis.axis("off")
        for row, method in enumerate(row_order()):
            axis.text(
                0.985,
                row,
                row_label(method, self.data.full_feature_count),
                ha="right",
                va="center",
                fontsize=7.4,
                color=method_color(method),
                clip_on=False,
                zorder=3,
            )

    def _draw_braces(self, axis: plt.Axes) -> None:
        # Tip toward the family name; hooks toward the method labels.
        x_tip = 0.40
        x_hook = 0.55
        for family, first, last in _family_spans():
            y_lo = first - 0.36
            y_hi = last + 0.36
            points = _brace_points(x_tip, x_hook, y_lo, y_hi)
            axis.plot(
                points[:, 0],
                points[:, 1],
                color=FAMILY_COLORS[family],
                lw=1.15,
                solid_capstyle="round",
                solid_joinstyle="round",
                clip_on=False,
                zorder=2,
            )
            axis.text(
                x_tip - 0.035,
                0.5 * (first + last),
                family_label(family),
                ha="right",
                va="center",
                fontsize=7.0,
                color=FAMILY_COLORS[family],
                clip_on=False,
                zorder=3,
            )

    def _draw_column_labels(self, axis: plt.Axes) -> None:
        # Screen-point offset: the y axis is inverted, so a negative offset
        # still moves the label downward on the page. Shared top edge.
        bottom = len(row_order()) - 0.5
        for column, transform in enumerate(TRANSFORM_ORDER):
            axis.annotate(
                TRANSFORM_LABELS[transform],
                xy=(column, bottom),
                xytext=(0, -4),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.6,
                color=_INK,
                linespacing=1.05,
                annotation_clip=False,
                clip_on=False,
                zorder=4,
            )

    def _draw_key(self, figure: Figure) -> None:
        style = self.style
        heat_left = (style.left_in + style.names_w_in + style.names_gap_in) / style.width_in
        key_y = (style.bottom_in + style.heat_h_in) / style.height_in + 0.012
        figure.text(
            heat_left,
            key_y,
            r"Top: median normalized drift    ·    Bottom: $\Delta$Macro-F1 (RF)",
            ha="left",
            va="bottom",
            fontsize=6.8,
            color=_INK,
        )

    def _style_colorbar(self, colorbar: Colorbar) -> None:
        colorbar.set_ticks([0.0, -0.3, -0.6, -0.9])
        colorbar.set_ticklabels(["0.0", f"{_MINUS}0.3", f"{_MINUS}0.6", f"{_MINUS}0.9"])
        colorbar.set_label(r"$\Delta$Macro-F1 (RF)", fontsize=7.2, labelpad=7, color=_INK)
        colorbar.ax.tick_params(
            labelsize=6.8,
            length=2.6,
            width=0.5,
            colors=_INK,
            direction="out",
        )
        colorbar.outline.set_linewidth(0.6)
        colorbar.outline.set_edgecolor(_INK)
        colorbar.solids.set_rasterized(True)
        colorbar.solids.set_edgecolor("face")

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
        plt.rcParams["axes.linewidth"] = 0.7
