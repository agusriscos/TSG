"""Manuscript Figure 1: deterministic TS2GD pipeline schematic.

The drawing is a vector flowchart, not a data graphic. Regime, family, and
method names come from :mod:`tsg.audit.publication_labels`. Family colors are
the Fig. S7 palette in :data:`tsg.audit.plotting.FAMILY_COLORS`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import (
    FAMILY_BASE_METHODS,
    FAMILY_PUBLICATION_ORDER,
    family_label,
    method_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_HAIRLINE = "#222222"
_MUTED = "#4a4a4a"
_FONT = "DejaVu Sans"

# Node scales from Table 2: Visibility n=N (connected, unweighted);
# Proximity n=N-(m-1)τ with m=3, τ=1; Transition OPN n≤m!=24
# (directed, weighted); Similarity n=⌊N/L⌋.
_FAMILY_SCALE: dict[str, str] = {
    "visibility": r"$n=N$ (connected, unweighted)",
    "proximity": r"$n=N-2$ (thresholded)",
    "transition": r"$n\leq 24$ (directed, weighted)",
    "similarity": r"$n=\lfloor N/L\rfloor$ (thresholded)",
}


@dataclass(frozen=True)
class PipelineFigureStyle:
    """Page geometry for the single-column ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. The ratio is panoramic (about 2.5:1). The
        height is about 12% shorter than the first schematic so columns 1,
        2, and 4 do not carry empty bands.
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Raster resolution. The schematic itself is vector; this value is the
        fallback used if a future artist is rasterized.
    """

    width_in: float = 7.16
    height_in: float = 2.70
    pad_inches: float = 0.06
    dpi: int = 300


def _tint(hex_color: str, white: float) -> str:
    """Blend ``hex_color`` toward white. ``white=1`` returns ``#ffffff``."""
    raw = hex_color.lstrip("#")
    channels = [int(raw[index : index + 2], 16) for index in (0, 2, 4)]
    mixed = [int(round(channel + (255 - channel) * white)) for channel in channels]
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _text_width_in(
    fig: plt.Figure,
    text: str,
    *,
    fontsize: float,
    fontweight: str,
) -> float:
    """Return the rendered width of ``text`` in inches."""
    probe = fig.text(
        0.0,
        0.0,
        text,
        fontsize=fontsize,
        fontweight=fontweight,
        fontfamily=_FONT,
        color=_INK,
        alpha=0.0,
    )
    fig.canvas.draw()
    extent = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    return float(extent.width / fig.dpi)


class PipelineSchematic:
    """Horizontal TS2GD architecture drawn for manuscript Figure 1."""

    def __init__(self, style: PipelineFigureStyle | None = None) -> None:
        self.style = style or PipelineFigureStyle()

    def build(self) -> plt.Figure:
        """Return the schematic with no global title.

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
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(0.0, style.width_in)
        ax.set_ylim(0.0, style.height_in)
        ax.set_axis_off()
        ax.add_patch(
            Rectangle(
                (0.0, 0.0),
                style.width_in,
                style.height_in,
                facecolor="white",
                edgecolor="none",
                zorder=-20,
                clip_on=False,
            )
        )
        self._draw(fig, ax)
        logger.info(
            "Built Figure 1 schematic at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_1.pdf``.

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

    def _draw(self, fig: plt.Figure, ax: plt.Axes) -> None:
        width = self.style.width_in
        height = self.style.height_in
        y0 = 0.05
        y1 = height - 0.05
        gap = 0.12
        side = 0.06
        widths = {
            "input": 0.92,
            "noise": 1.14,
            "families": 2.16,
            "descriptors": 1.08,
            "audit": 1.26,
        }
        occupied = sum(widths.values()) + 4 * gap
        if occupied > width - 2 * side + 1e-6:
            raise ValueError(
                f"Figure 1 columns ({occupied:.2f} in) exceed the canvas "
                f"({width - 2 * side:.2f} in)."
            )
        x_cursor = side + (width - 2 * side - occupied) / 2.0
        columns: dict[str, tuple[float, float]] = {}
        for name in ("input", "noise", "families", "descriptors", "audit"):
            columns[name] = (x_cursor, widths[name])
            x_cursor += widths[name] + gap

        self._column_box(fig, ax, *columns["input"], y0, y1, "Trajectory")
        self._column_box(fig, ax, *columns["noise"], y0, y1, "Decoupled noise")
        self._column_box(fig, ax, *columns["families"], y0, y1, "Concurrent mapping")
        self._column_box(fig, ax, *columns["descriptors"], y0, y1, "Descriptors")
        self._column_box(fig, ax, *columns["audit"], y0, y1, "Audit")

        names = ("input", "noise", "families", "descriptors", "audit")
        for left, right in zip(names, names[1:]):
            x_left = columns[left][0] + columns[left][1]
            x_right = columns[right][0]
            self._arrow(ax, x_left + 0.02, x_right - 0.02, (y0 + y1) / 2.0)

        body_top = y1 - 0.30
        body_bottom = y0 + 0.04
        clean, noisy = _schematic_series()
        self._trace_lo = float(min(clean.min(), noisy.min()))
        self._trace_hi = float(max(clean.max(), noisy.max()))
        self._clean = clean
        self._noisy = noisy
        self._draw_input(fig, ax, columns["input"], body_bottom, body_top)
        self._draw_noise(fig, ax, columns["noise"], body_bottom, body_top)
        self._draw_families(fig, ax, columns["families"], body_bottom, body_top)
        self._draw_descriptors(fig, ax, columns["descriptors"], body_bottom, body_top)
        self._draw_audit(fig, ax, columns["audit"], body_bottom, body_top)

    def _column_box(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        x: float,
        w: float,
        y0: float,
        y1: float,
        title: str,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y0),
                w,
                y1 - y0,
                boxstyle="round,pad=0,rounding_size=0.06",
                facecolor="#f7f7f7",
                edgecolor=_HAIRLINE,
                linewidth=0.7,
                mutation_aspect=1.0,
                zorder=1,
                clip_on=False,
            )
        )
        title_size = 8.0
        while (
            _text_width_in(fig, title, fontsize=title_size, fontweight="bold") > w - 0.12
            and title_size > 6.4
        ):
            title_size -= 0.2
        ax.text(
            x + w / 2.0,
            y1 - 0.14,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=_INK,
            fontfamily=_FONT,
            zorder=3,
            clip_on=False,
        )
        rule_y = y1 - 0.25
        ax.plot(
            [x + 0.08, x + w - 0.08],
            [rule_y, rule_y],
            color="#b5b5b5",
            lw=0.5,
            solid_capstyle="butt",
            zorder=3,
            clip_on=False,
        )

    def _arrow(self, ax: plt.Axes, x0: float, x1: float, y: float) -> None:
        ax.annotate(
            "",
            xy=(x1, y),
            xytext=(x0, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": _INK,
                "lw": 0.8,
                "mutation_scale": 7.5,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            zorder=4,
            clip_on=False,
        )

    def _draw_input(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        column: tuple[float, float],
        y0: float,
        y1: float,
    ) -> None:
        x, w = column
        wave_top, wave_bottom, wave_h = self._wave_frame(y0, y1)
        self._plot_traces(
            ax,
            x + 0.10,
            wave_bottom,
            w - 0.20,
            wave_h,
            [(self._clean, _INK, 0.95)],
        )
        self._stack(
            fig,
            ax,
            x + w / 2.0,
            wave_bottom - 0.08,
            [
                (r"$\mathbf{x}\in\mathbb{R}^{N}$", 8.0, "normal"),
                ("12 desaturated", 6.2, "normal"),
                ("regimes", 6.2, "normal"),
                ("raw levels", 6.2, "normal"),
                (r"seed $(d,\,r)$", 6.2, "normal"),
            ],
            anchor="top",
        )

    def _wave_frame(self, y0: float, y1: float) -> tuple[float, float, float]:
        """Place both traces on one vertical frame, centered in the column body.

        The frame is sized from the taller caption (column 2) so the two
        waveforms stay aligned.

        Returns
        -------
        tuple of float
            ``(wave_top, wave_bottom, wave_height)`` in inches.
        """
        wave_h = 0.62
        caption_h = sum(size / 72.0 * 1.16 for size in (6.6, 5.8, 7.0, 6.2, 5.6, 5.6, 5.2))
        group_h = wave_h + 0.10 + caption_h
        wave_top = (y0 + y1 + group_h) / 2.0
        return wave_top, wave_top - wave_h, wave_h

    def _plot_traces(
        self,
        ax: plt.Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        traces: list[tuple[np.ndarray, str, float]],
    ) -> None:
        """Draw schematic traces on the shared clean/noisy scale.

        Parameters
        ----------
        traces
            ``(series, color, linewidth)`` in back-to-front order. Both
            columns use :attr:`_trace_lo` and :attr:`_trace_hi`, so the
            clean curve occupies the same vertical position in each panel.
        """
        span = max(self._trace_hi - self._trace_lo, 1e-6)
        phase = np.linspace(0.0, 1.0, traces[0][0].shape[0])
        zero = y + 0.08 * h + (0.0 - self._trace_lo) / span * 0.84 * h
        ax.plot(
            [x, x + w],
            [zero, zero],
            color="#d0d0d0",
            lw=0.4,
            zorder=2,
            clip_on=False,
        )
        xs = x + phase * w
        for series, color, width in traces:
            ys = y + 0.08 * h + (series - self._trace_lo) / span * 0.84 * h
            ax.plot(
                xs,
                ys,
                color=color,
                lw=width,
                solid_capstyle="round",
                zorder=3,
                clip_on=False,
            )

    def _draw_noise(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        column: tuple[float, float],
        y0: float,
        y1: float,
    ) -> None:
        x, w = column
        wave_top, wave_bottom, wave_h = self._wave_frame(y0, y1)
        self._plot_traces(
            ax,
            x + 0.08,
            wave_bottom,
            w - 0.16,
            wave_h,
            [(self._clean, "#8a8a8a", 1.6), (self._noisy, "#1a1a1a", 0.85)],
        )
        self._stack(
            fig,
            ax,
            x + w / 2.0,
            wave_bottom - 0.08,
            [
                ("Additive Gaussian", 6.6, "bold"),
                ("independent stream", 5.8, "normal"),
                (r"$\mathbf{y}=\mathbf{x}+\boldsymbol{\varepsilon}$", 7.0, "normal"),
                ("Primary cell", 6.2, "bold"),
                (r"$N=1500$, SNR $=20$ dB", 5.6, "normal"),
                (r"$R=20$", 5.6, "normal"),
                ("(+ aux. cells, Table S1)", 5.2, "normal", _MUTED),
            ],
            leading=1.16,
            anchor="top",
        )

    def _draw_families(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        column: tuple[float, float],
        y0: float,
        y1: float,
    ) -> None:
        x, w = column
        gap = 0.032
        vis_h = 0.82
        other_h = (y1 - y0 - vis_h - 3 * gap) / 3.0
        cursor = y1
        for family in FAMILY_PUBLICATION_ORDER:
            band_h = vis_h if family == "visibility" else other_h
            cursor -= band_h
            self._family_band(fig, ax, x + 0.07, cursor, w - 0.14, band_h, family)
            cursor -= gap

    def _family_band(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        family: str,
    ) -> None:
        color = FAMILY_COLORS[family]
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.045",
                facecolor=_tint(color, 0.86),
                edgecolor=color,
                linewidth=0.7,
                mutation_aspect=1.0,
                zorder=2,
                clip_on=False,
            )
        )
        ax.add_patch(
            Rectangle(
                (x, y + 0.04),
                0.055,
                h - 0.08,
                facecolor=color,
                edgecolor="none",
                zorder=3,
                clip_on=False,
            )
        )
        label = family_label(family)
        methods = tuple(method_label(name) for name in FAMILY_BASE_METHODS[family])
        chip_h = 0.20
        chip_size = 6.2
        name_y = y + h - 0.14
        ax.text(
            x + 0.10,
            name_y,
            label,
            ha="left",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=color,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        self._method_row(
            fig,
            ax,
            x,
            name_y - chip_h / 2.0,
            w,
            chip_h,
            methods,
            color,
            fontsize=chip_size,
            dashed=False,
        )
        scale = _FAMILY_SCALE[family]
        scale_size = 5.4
        if family == "visibility":
            self._visibility_dhvg(fig, ax, x, y, w, color, chip_h, chip_size, name_y)
            scale_y = name_y - 0.18
        else:
            scale_y = y + 0.09
        ax.text(
            x + 0.10,
            scale_y,
            scale,
            ha="left",
            va="center",
            fontsize=scale_size,
            color=_MUTED,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )

    def _visibility_dhvg(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        x: float,
        y: float,
        w: float,
        color: str,
        chip_h: float,
        chip_size: float,
        name_y: float,
    ) -> None:
        """Dashed dHVG chip, kept outside the eight-graph matrix D."""
        dhvg = method_label("dHVG")
        chip_w = self._chip_width(fig, dhvg, chip_size)
        chip_x = x + w - 0.08 - chip_w
        # Clear of the HVG chip, whose bottom sits at name_y - chip_h/2.
        chip_y = name_y - 1.5 * chip_h - 0.06
        self._chip(
            ax,
            chip_x,
            chip_y,
            chip_w,
            chip_h,
            dhvg,
            edge=color,
            face="white",
            dashed=True,
        )
        ax.text(
            x + w - 0.08,
            chip_y - 0.09,
            "RQ3 only · excluded from D",
            ha="right",
            va="center",
            fontsize=5.2,
            fontstyle="italic",
            color=color,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        ax.text(
            x + w - 0.08,
            chip_y - 0.175,
            r"$\rightarrow D_{\mathrm{KL}}$ (RQ3)",
            ha="right",
            va="center",
            fontsize=5.2,
            color=color,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )

    def _method_row(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        methods: tuple[str, ...],
        color: str,
        *,
        fontsize: float,
        dashed: bool,
    ) -> None:
        gap = 0.05
        widths = [self._chip_width(fig, name, fontsize) for name in methods]
        total = sum(widths) + gap * (len(methods) - 1)
        cursor = x + w - 0.08 - total
        for name, chip_w in zip(methods, widths):
            self._chip(
                ax,
                cursor,
                y,
                chip_w,
                h,
                name,
                edge=color,
                face="white",
                dashed=dashed,
            )
            cursor += chip_w + gap

    def _chip_width(self, fig: plt.Figure, text: str, fontsize: float) -> float:
        return _text_width_in(fig, text, fontsize=fontsize, fontweight="normal") + 0.12

    def _chip(
        self,
        ax: plt.Axes,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        edge: str,
        face: str,
        dashed: bool,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.7,
                linestyle=(0, (1.6, 1.1)) if dashed else "solid",
                mutation_aspect=1.0,
                zorder=3,
                clip_on=False,
            )
        )
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="normal",
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )

    def _draw_descriptors(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        column: tuple[float, float],
        y0: float,
        y1: float,
    ) -> None:
        x, w = column
        cx = x + w / 2.0
        math_label = r"$\mathbf{D}\in\mathbb{R}^{16\times 8}$"
        math_size = 6.5
        while (
            _text_width_in(fig, math_label, fontsize=math_size, fontweight="normal")
            > w - 0.10
            and math_size > 5.4
        ):
            math_size -= 0.15
        top = (y0 + y1) / 2.0 + 0.78
        ax.text(
            cx,
            top,
            "16 per graph",
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        ax.text(
            cx,
            top - 0.15,
            "(10 top., 4 spec., 2 dir.)",
            ha="center",
            va="center",
            fontsize=5.6,
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        grid_w = w - 0.16
        grid_h = 0.40
        grid_x = x + 0.08
        grid_y = top - 0.64
        self._matrix_icon(ax, grid_x, grid_y, grid_w, grid_h)
        ax.text(
            cx,
            grid_y - 0.11,
            math_label,
            ha="center",
            va="center",
            fontsize=math_size,
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        ax.text(
            cx,
            grid_y - 0.26,
            "unsupervised filter",
            ha="center",
            va="center",
            fontsize=5.5,
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        ax.annotate(
            "",
            xy=(cx, grid_y - 0.46),
            xytext=(cx, grid_y - 0.32),
            arrowprops={
                "arrowstyle": "-|>",
                "color": _INK,
                "lw": 0.7,
                "mutation_scale": 6.0,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            zorder=4,
            clip_on=False,
        )
        box_w = w - 0.20
        box_h = 0.26
        box_x = x + 0.10
        box_y = grid_y - 0.78
        ax.add_patch(
            FancyBboxPatch(
                (box_x, box_y),
                box_w,
                box_h,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor="white",
                edgecolor=_INK,
                linewidth=0.7,
                zorder=3,
                clip_on=False,
            )
        )
        ax.text(
            cx,
            box_y + box_h / 2.0,
            "105 active",
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )
        ax.text(
            cx,
            box_y - 0.12,
            "128 → 105 active",
            ha="center",
            va="center",
            fontsize=5.6,
            color=_INK,
            fontfamily=_FONT,
            zorder=4,
            clip_on=False,
        )

    def _matrix_icon(self, ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
        """Four family blocks standing for the 16×8 descriptor matrix."""
        gap = 0.012
        block_w = (w - 3 * gap) / 4.0
        rows = 8
        for index, family in enumerate(FAMILY_PUBLICATION_ORDER):
            color = FAMILY_COLORS[family]
            bx = x + index * (block_w + gap)
            ax.add_patch(
                FancyBboxPatch(
                    (bx, y),
                    block_w,
                    h,
                    boxstyle="round,pad=0,rounding_size=0.02",
                    facecolor=_tint(color, 0.62),
                    edgecolor=color,
                    linewidth=0.55,
                    zorder=3,
                    clip_on=False,
                )
            )
            for row in range(1, rows):
                yy = y + h * row / rows
                ax.plot(
                    [bx + 0.012, bx + block_w - 0.012],
                    [yy, yy],
                    color="white",
                    lw=0.35,
                    solid_capstyle="butt",
                    zorder=4,
                    clip_on=False,
                )

    def _draw_audit(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        column: tuple[float, float],
        y0: float,
        y1: float,
    ) -> None:
        x, w = column
        blocks = (
            ("RQ1", "Discriminability", "and frontiers"),
            ("RQ2", "PID, Ω, Shapley", "and Pareto"),
            ("RQ3", "Surrogates and", "dHVG irreversibility"),
            ("RQ4", "Invariance under", "6 perturbations"),
            ("RQ5", "N×SNR maps and", "decoupled failure modes"),
        )
        gap = 0.045
        box_h = (y1 - y0 - gap * (len(blocks) - 1)) / len(blocks)
        cursor = y1
        for rq_id, line_a, line_b in blocks:
            cursor -= box_h
            pad_x = 0.06
            ax.add_patch(
                FancyBboxPatch(
                    (x + pad_x, cursor),
                    w - 2 * pad_x,
                    box_h - 0.01,
                    boxstyle="round,pad=0,rounding_size=0.04",
                    facecolor="white",
                    edgecolor="#4a4a4a",
                    linewidth=0.6,
                    mutation_aspect=1.0,
                    zorder=2,
                    clip_on=False,
                )
            )
            cx = x + w / 2.0
            cy = cursor + (box_h - 0.01) / 2.0
            self._stack(
                fig,
                ax,
                cx,
                cy,
                [
                    (rq_id, 7.2, "bold"),
                    (line_a, 6.15, "normal"),
                    (line_b, 6.15, "normal"),
                ],
                leading=1.05,
            )
            cursor -= gap

    def _stack(
        self,
        fig: plt.Figure,
        ax: plt.Axes,
        x: float,
        y_center: float,
        lines: list[tuple[str, float, str] | tuple[str, float, str, str]],
        *,
        leading: float = 1.22,
        anchor: str = "center",
    ) -> None:
        parsed = [_parse_line(line) for line in lines]
        heights = [fontsize / 72.0 * leading for _, fontsize, _, _ in parsed]
        if anchor == "top":
            cursor = y_center
        else:
            cursor = y_center + sum(heights) / 2.0
        for (text, fontsize, weight, color), line_h in zip(parsed, heights):
            cursor -= line_h / 2.0
            if text:
                ax.text(
                    x,
                    cursor,
                    text,
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    fontweight=weight,
                    color=color,
                    fontfamily=_FONT,
                    zorder=4,
                    clip_on=False,
                )
            cursor -= line_h / 2.0


def _schematic_series() -> tuple[np.ndarray, np.ndarray]:
    """Closed-form trace and a fixed schematic additive perturbation.

    The perturbation illustrates :math:`y=x+\\varepsilon`. It is not a
    realization from the evaluation cell.

    Returns
    -------
    tuple of ndarray
        ``(clean, noisy)`` on a common sample grid.
    """
    phase = np.linspace(0.0, 1.0, 180)
    clean = (
        0.62 * np.sin(2.0 * np.pi * phase * 2.15)
        + 0.28 * np.sin(2.0 * np.pi * phase * 5.4 + 0.7)
    )
    clean = clean / float(np.max(np.abs(clean)))
    knots = np.random.default_rng(0).normal(0.0, 1.0, size=18)
    grid = np.linspace(0.0, 1.0, knots.size)
    phase = np.linspace(0.0, 1.0, clean.size)
    epsilon = np.interp(phase, grid, knots)
    epsilon *= 0.42 / float(np.max(np.abs(epsilon)))
    return clean, clean + epsilon


def _parse_line(
    line: tuple[str, float, str] | tuple[str, float, str, str],
) -> tuple[str, float, str, str]:
    if len(line) == 3:
        text, fontsize, weight = line
        return text, fontsize, weight, _INK
    text, fontsize, weight, color = line
    return text, fontsize, weight, color
