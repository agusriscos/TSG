"""Supplementary Figure S6: family-level aggregate invariance under six perturbations.

Companion to main-text Figure 7 (method-resolved RQ4 matrix). Panel (a) is the
Random Forest dual matrix at family and full-matrix aggregates; panel (b) is
the logistic-regression out-of-distribution :math:`\\Delta` Macro-F1
cross-check. Both panels share the Figure 7 cream-to-crimson scale on
:math:`[-0.9, 0.0]`. Values come from the cached clean :math:`N=1500`
invariance tables (Table S3, Panels B and C). This module does not recompute
graphs, descriptors, or classifiers.

Row order is Visibility, Proximity, Transition, Similarity, then Full (105)
separated by a horizontal rule. Column order is Table S6. Family colors are
the Fig. S7 palette in :data:`tsg.audit.plotting.FAMILY_COLORS`, with
near-black for the full matrix.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from tsg.audit.manuscript_figure7 import (
    DELTA_VMAX,
    DELTA_VMIN,
    OOD_CMAP,
    TRANSFORM_LABELS,
    TRANSFORM_ORDER,
    annotation_color,
    cell_text,
    default_tables_dir,
    format_three,
)
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import FAMILY_PUBLICATION_ORDER, family_label

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_RF = "random_forest"
_LR = "logistic"
_MINUS = "\u2212"
_STABILITY = "b4_inv_stability_matrix.csv"
_DELTA = "b4_inv_delta_f1.csv"
_FULL_FEATURES = Decimal("105")


@dataclass(frozen=True)
class FigureS6Style:
    """Stacked two-panel canvas for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches Figure 7 so the included
        PDF sits flush under ``width=\\textwidth``.
    pad_inches
        Outer padding for ``savefig(..., bbox_inches="tight")``. Kept at
        least 0.14 so panel letters and column labels survive the MediaBox.
    dpi
        Raster resolution of the heatmaps. Text and the colorbar stay vector.
    """

    width_in: float = 7.04
    height_in: float = 6.90
    # Outer MediaBox air after the tight content bbox (incl. ``ΔMacro-F1``).
    pad_inches: float = 0.18
    dpi: int = 300
    left_in: float = 0.34
    names_w_in: float = 1.28
    names_gap_in: float = 0.04
    # Leave room right of the colorbar for tick labels plus a full-width
    # figure-level ``ΔMacro-F1`` (colorbar axes clip their own ylabel in PDF).
    heat_w_in: float = 4.16
    cbar_gap_in: float = 0.12
    cbar_w_in: float = 0.14
    panel_gap_in: float = 0.52
    bottom_in: float = 0.58
    heat_h_in: float = 2.36
    key_clearance_in: float = 0.22
    # Inches from the colorbar's right spine to the label anchor (clears ticks).
    colorbar_label_offset_in: float = 0.32


@dataclass(frozen=True)
class FamilyInvarianceCell:
    """One family–perturbation pair from the cached RQ4 tables.

    Tokens keep the CSV decimal text so printed rounding never passes through
    a binary float.
    """

    family: str
    transform: str
    drift: str
    delta_rf: str
    delta_lr: str

    @property
    def drift_value(self) -> float:
        """Median normalized drift as a float, for tests."""
        return float(self.drift)

    @property
    def delta_rf_value(self) -> float:
        """Random Forest :math:`\\Delta` Macro-F1 as a float."""
        return float(self.delta_rf)

    @property
    def delta_lr_value(self) -> float:
        """Logistic regression :math:`\\Delta` Macro-F1 as a float."""
        return float(self.delta_lr)

    def annotation_rf(self) -> str:
        """Two-line text for panel (a): drift above RF :math:`\\Delta` Macro-F1."""
        return cell_text(self.drift, self.delta_rf)

    def annotation_lr(self) -> str:
        """Two-line text for panel (b): drift above LR :math:`\\Delta` Macro-F1."""
        return cell_text(self.drift, self.delta_lr)


@dataclass(frozen=True)
class FigureS6Data:
    """Cached RQ4 family aggregates behind Figure S6."""

    cells: tuple[FamilyInvarianceCell, ...]
    full_feature_count: str

    def cell(self, family: str, transform: str) -> FamilyInvarianceCell:
        """Return the unique cell for ``family`` and ``transform``."""
        matches = [
            row
            for row in self.cells
            if row.family == family and row.transform == transform
        ]
        if len(matches) != 1:
            raise KeyError(
                f"expected one cell for {family}/{transform}, found {len(matches)}"
            )
        return matches[0]


def row_order() -> tuple[str, ...]:
    """Four family aggregates in Table 2 order, then ``full``."""
    return FAMILY_PUBLICATION_ORDER + ("full",)


def row_label(family: str, feature_count: str) -> str:
    """Publication name of a matrix row, including the full-matrix width."""
    if family == "full":
        return f"Full ({int(Decimal(feature_count))})"
    return family_label(family)


def row_color(family: str) -> str:
    """Fig. S7 family color, or near-black for the full matrix."""
    if family == "full":
        return _FULL
    return FAMILY_COLORS[family]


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


def load_figure_s6_data(tables_dir: Path | None = None) -> FigureS6Data:
    """Load family-level drift and RF/LR :math:`\\Delta` Macro-F1.

    Parameters
    ----------
    tables_dir
        Directory that holds the ``b4_inv_*.csv`` exports. Defaults to the
        N=1500 paper bundle.

    Returns
    -------
    FigureS6Data
        One cell per family aggregate and perturbation, plus the full matrix.

    Raises
    ------
    ValueError
        If a required column, cell, or the 105-feature full matrix is absent,
        or if ``delta_f1`` disagrees with the stored F1 pair.
    """
    directory = default_tables_dir() if tables_dir is None else Path(tables_dir)
    stability_path = directory / _STABILITY
    delta_path = directory / _DELTA
    stability = pd.read_csv(stability_path, dtype=str)
    delta = pd.read_csv(delta_path, dtype=str)
    _require_columns(
        stability,
        ("family", "transform", "normalized_error_median", "n_features"),
        stability_path,
    )
    _require_columns(
        delta,
        ("family", "transform", "model", "f1_clean", "f1_perturbed", "delta_f1"),
        delta_path,
    )
    drift_index = _index_frame(stability, ("family", "transform"), stability_path)
    rf_delta = delta.loc[delta["model"].str.strip() == _RF].copy()
    lr_delta = delta.loc[delta["model"].str.strip() == _LR].copy()
    rf_index = _index_frame(rf_delta, ("family", "transform"), delta_path)
    lr_index = _index_frame(lr_delta, ("family", "transform"), delta_path)

    cells: list[FamilyInvarianceCell] = []
    for family in row_order():
        for transform in TRANSFORM_ORDER:
            drift_row = drift_index.get((family, transform))
            rf_row = rf_index.get((family, transform))
            lr_row = lr_index.get((family, transform))
            where = f"{family}/{transform}"
            if drift_row is None or rf_row is None or lr_row is None:
                raise ValueError(f"missing cached RQ4 family cell {where}")
            _assert_delta_identity(
                rf_row["f1_clean"],
                rf_row["f1_perturbed"],
                rf_row["delta_f1"],
                f"{where}/RF",
            )
            _assert_delta_identity(
                lr_row["f1_clean"],
                lr_row["f1_perturbed"],
                lr_row["delta_f1"],
                f"{where}/LR",
            )
            cells.append(
                FamilyInvarianceCell(
                    family=family,
                    transform=transform,
                    drift=drift_row["normalized_error_median"],
                    delta_rf=rf_row["delta_f1"],
                    delta_lr=lr_row["delta_f1"],
                )
            )
    full_affine = drift_index.get(("full", "affine"))
    if full_affine is None:
        raise ValueError("missing full/affine feature count")
    feature_count = Decimal(full_affine["n_features"])
    if feature_count != _FULL_FEATURES:
        raise ValueError(f"full matrix width is {feature_count}, expected 105")
    logger.info(
        "Loaded Figure S6 family invariance matrix: %d rows x %d perturbations",
        len(row_order()),
        len(TRANSFORM_ORDER),
    )
    return FigureS6Data(cells=tuple(cells), full_feature_count=str(int(feature_count)))


class FamilyInvarianceFigure:
    """Two-panel Figure S6 for family-level aggregate invariance.

    Parameters
    ----------
    data
        Cached tables. Loaded from the evaluation-cell bundle when omitted.
    style
        Canvas size and PDF padding.
    """

    def __init__(
        self,
        data: FigureS6Data | None = None,
        style: FigureS6Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure_s6_data()
        self.style = style if style is not None else FigureS6Style()
        self._colorbar_geom: tuple[float, float, float, float] | None = None
        self._colorbar: Colorbar | None = None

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
        names_a, heat_a, names_b, heat_b, colorbar_ax = self._add_axes(figure)
        image_a = self._draw_heatmap(heat_a, model=_RF)
        image_b = self._draw_heatmap(heat_b, model=_LR)
        self._draw_labels(names_a)
        self._draw_labels(names_b)
        self._draw_column_labels(heat_a)
        self._draw_column_labels(heat_b)
        self._draw_key(figure, panel="a")
        self._draw_key(figure, panel="b")
        self._panel_letter(figure, "a")
        self._panel_letter(figure, "b")
        # Share one color scale: attach the bar to panel (a)'s image, which
        # already uses the same clim and cmap as panel (b). ``extend="min"``
        # marks cells with ΔMacro-F1 < -0.9 while keeping clim [-0.9, 0.0].
        colorbar = figure.colorbar(image_a, cax=colorbar_ax, extend="min")
        self._colorbar = colorbar
        self._style_colorbar(colorbar)
        self._draw_colorbar_label(figure)
        # Keep a second mappable registered so tight layout still sees both.
        _ = image_b
        logger.info(
            "Built Figure S6 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return figure

    def save(self, path: Path) -> Path:
        """Write the PDF and close the figure.

        The heatmaps are rasterized at ``style.dpi``. Text and the colorbar
        ticks stay vector. The colorbar title is a figure-level text artist
        (not ``Colorbar.set_label``) so the PDF backend cannot clip it to the
        narrow colorbar axes. ``pad_inches`` (default 0.18) leaves clean air
        on all four sides of the tight MediaBox.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S6.pdf``.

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

    def _panel_bottom(self, panel: str) -> float:
        style = self.style
        if panel == "b":
            return style.bottom_in
        return style.bottom_in + style.heat_h_in + style.panel_gap_in

    def _add_axes(
        self,
        figure: Figure,
    ) -> tuple[Axes, Axes, Axes, Axes, Axes]:
        style = self.style
        names_left = style.left_in
        heat_left = names_left + style.names_w_in + style.names_gap_in
        colorbar_left = heat_left + style.heat_w_in + style.cbar_gap_in
        colorbar_right = colorbar_left + style.cbar_w_in
        # Ticks (~0.28 in) + full rotated label (~0.18 in) + in-canvas air.
        label_room = style.width_in - colorbar_right
        if label_room < 0.70:
            raise ValueError(
                f"colorbar label room is {label_room:.2f} in; need at least 0.70 in"
            )
        bottom_a = self._panel_bottom("a")
        bottom_b = self._panel_bottom("b")
        # Shared colorbar spans both heatmaps and the gap between them.
        cbar_bottom = bottom_b
        cbar_height = (bottom_a + style.heat_h_in) - bottom_b
        self._colorbar_geom = (colorbar_left, cbar_bottom, style.cbar_w_in, cbar_height)
        names_a = figure.add_axes(
            self._rect(names_left, bottom_a, style.names_w_in, style.heat_h_in)
        )
        heat_a = figure.add_axes(
            self._rect(heat_left, bottom_a, style.heat_w_in, style.heat_h_in)
        )
        names_b = figure.add_axes(
            self._rect(names_left, bottom_b, style.names_w_in, style.heat_h_in)
        )
        heat_b = figure.add_axes(
            self._rect(heat_left, bottom_b, style.heat_w_in, style.heat_h_in)
        )
        colorbar_ax = figure.add_axes(
            self._rect(colorbar_left, cbar_bottom, style.cbar_w_in, cbar_height)
        )
        return names_a, heat_a, names_b, heat_b, colorbar_ax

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

    def _draw_heatmap(self, axis: Axes, *, model: str) -> AxesImage:
        rows = row_order()
        if model == _RF:
            matrix = np.array(
                [
                    [
                        self.data.cell(family, transform).delta_rf_value
                        for transform in TRANSFORM_ORDER
                    ]
                    for family in rows
                ],
                dtype=float,
            )
        elif model == _LR:
            matrix = np.array(
                [
                    [
                        self.data.cell(family, transform).delta_lr_value
                        for transform in TRANSFORM_ORDER
                    ]
                    for family in rows
                ],
                dtype=float,
            )
        else:
            raise ValueError(f"unknown model {model!r}")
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
        axis.set_ylim(n_rows - 0.5, -0.5)
        axis.set_autoscale_on(False)
        axis.set_xticks([])
        axis.set_yticks([])
        self._draw_grid(axis, n_rows, n_cols)
        for row, family in enumerate(rows):
            for column, transform in enumerate(TRANSFORM_ORDER):
                cell = self.data.cell(family, transform)
                if model == _RF:
                    text = cell.annotation_rf()
                    delta = cell.delta_rf_value
                else:
                    text = cell.annotation_lr()
                    delta = cell.delta_lr_value
                axis.text(
                    column,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    color=annotation_color(delta),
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

    def _draw_grid(self, axis: Axes, n_rows: int, n_cols: int) -> None:
        # Full-matrix row is the last entry; separate it with an ink rule.
        full_boundary = n_rows - 1.5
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
            if abs(y - full_boundary) < 1e-9:
                continue
            axis.plot(
                [-0.5, n_cols - 0.5],
                [y, y],
                color="white",
                lw=0.8,
                zorder=2,
                solid_capstyle="butt",
            )
        axis.plot(
            [-0.5, n_cols - 0.5],
            [full_boundary, full_boundary],
            color=_INK,
            lw=1.05,
            zorder=3,
            solid_capstyle="butt",
        )

    def _draw_labels(self, axis: Axes) -> None:
        n_rows = len(row_order())
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(n_rows - 0.5, -0.5)
        axis.set_autoscale_on(False)
        axis.axis("off")
        for row, family in enumerate(row_order()):
            axis.text(
                0.98,
                row,
                row_label(family, self.data.full_feature_count),
                ha="right",
                va="center",
                fontsize=7.6,
                color=row_color(family),
                clip_on=False,
                zorder=3,
            )

    def _draw_column_labels(self, axis: Axes) -> None:
        bottom = len(row_order()) - 0.5
        for column, transform in enumerate(TRANSFORM_ORDER):
            axis.annotate(
                TRANSFORM_LABELS[transform],
                xy=(column, bottom),
                xytext=(0, -4),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.8,
                color=_INK,
                linespacing=1.05,
                annotation_clip=False,
                clip_on=False,
                zorder=4,
            )

    def _draw_key(self, figure: Figure, *, panel: str) -> None:
        style = self.style
        heat_left = (style.left_in + style.names_w_in + style.names_gap_in) / style.width_in
        bottom = self._panel_bottom(panel)
        key_y = (bottom + style.heat_h_in) / style.height_in + 0.010
        if panel == "a":
            label = (
                r"Top: median normalized drift    ·    "
                r"Bottom: $\Delta$Macro-F1 (RF)"
            )
        else:
            label = (
                r"Top: median normalized drift    ·    "
                r"Bottom: $\Delta$Macro-F1 (LR)"
            )
        figure.text(
            heat_left,
            key_y,
            label,
            ha="left",
            va="bottom",
            fontsize=6.8,
            color=_INK,
        )

    def _panel_letter(self, figure: Figure, panel: str) -> None:
        style = self.style
        bottom = self._panel_bottom(panel)
        # Sit just above the heatmap top-left, clear of the tight MediaBox.
        x = 0.06 / style.width_in
        y = (bottom + style.heat_h_in + 0.12) / style.height_in
        figure.text(
            x,
            y,
            f"({panel})",
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=_INK,
        )

    def _style_colorbar(self, colorbar: Colorbar) -> None:
        colorbar.set_ticks([0.0, -0.3, -0.6, -0.9])
        colorbar.set_ticklabels(["0.0", f"{_MINUS}0.3", f"{_MINUS}0.6", f"{_MINUS}0.9"])
        # Title is drawn with ``_draw_colorbar_label``: Colorbar.set_label is
        # clipped to the narrow cax by the PDF backend even with clip_on=False.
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

    def _draw_colorbar_label(self, figure: Figure) -> None:
        """Draw ``ΔMacro-F1`` in figure coordinates, clear of the colorbar axes."""
        if self._colorbar_geom is None:
            raise RuntimeError("colorbar geometry is not set")
        style = self.style
        left_in, bottom_in, width_in, height_in = self._colorbar_geom
        x_in = left_in + width_in + style.colorbar_label_offset_in
        y_in = bottom_in + 0.5 * height_in
        # Keep a full ~0.18 in glyph width plus >=0.14 in pad inside the canvas.
        right_clearance = style.width_in - x_in
        if right_clearance < 0.32:
            raise ValueError(
                f"colorbar title clearance is {right_clearance:.2f} in; need at least 0.32 in"
            )
        # Unicode delta (DejaVu) avoids mathtext box quirks in the PDF backend.
        figure.text(
            x_in / style.width_in,
            y_in / style.height_in,
            "\u0394Macro-F1",
            fontsize=7.4,
            color=_INK,
            rotation=90,
            ha="center",
            va="center",
            clip_on=False,
            fontname=_FONT,
        )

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
