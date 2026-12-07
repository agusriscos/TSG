#!/usr/bin/env python3
"""Render supplementary Figure S9 with CSF finish refinements.

All S9-only visual overrides live here so ``manuscript_figure8.py`` and
``Figure_8.pdf`` stay untouched. Numeric audits still call the shared
RQ5 / Table S4 validators.

Point budget on W = 468.30 pt (textwidth, scale 1:1). Axes are placed
with ``fig.add_axes`` and ``aspect='auto'`` so the cell size in points is
exactly the budget below (no ``box_aspect`` letterboxing).

Horizontal
    left margin          35.00 pt   N + 1500/1000/500 + 4 pt pad
    family gutters        4.80 pt × 3
    gap before Full       9.50 pt
    cell width           17.62 pt × 20
    Full → colorbar       6.00 pt
    colorbar width        7.80 pt
    remainder            ticks + 3 pt + Macro-F1/ΔF1 + 2 pt

Vertical (h_cell = 0.93 × w_cell)
    bottom band          26 pt   ∞/20/10/0 + SNR (dB)
    panel (b)            3 × h_cell
    inter-panel gap      26 pt   holds (b)
    panel (a)            3 × h_cell
    top band             20 pt   (a), family titles, ≥0.80 key
"""

from __future__ import annotations

import logging
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from tsg.audit.manuscript_figure8 import (
    _BORDER_INK,
    _F1_CMAP,
    _F1_NORM,
    _F1_VMAX,
    _F1_VMIN,
    _INK,
    _LR,
    _N_DISPLAY,
    _PHASE_VIEWS,
    _RF,
    _SNR_DISPLAY,
    PhaseMapFigure,
    envelope_segments,
    exact_signed_delta,
    format_macro_f1_cell,
    load_figure8_data,
    snr_label,
    verify_figure_s9_numerics,
    view_color,
    view_name,
)

logger = logging.getLogger(__name__)

_MINUS = "\u2212"
_DELTA_VMIN = -0.20
_DELTA_VMAX = 0.06
_RDBU_HI = 0.65
_ENVELOPE_2DP = Decimal("0.80")

_TEXTWIDTH_PT = 468.30
_W_PT = _TEXTWIDTH_PT
_W_CELL = 17.62
_H_CELL = 0.93 * _W_CELL
_MAT_W = 4.0 * _W_CELL
_MAT_H = 3.0 * _H_CELL
_GUTTER = 4.80
_FULL_GAP = 9.50
_LEFT = 35.00
_CBAR_GAP = 6.00
_CBAR_W = 7.80
_BOTTOM = 26.00
_PANEL_GAP = 26.00
_TOP = 20.00
_Y_B = _BOTTOM
_Y_A = _BOTTOM + _MAT_H + _PANEL_GAP
_H_PT = _Y_A + _MAT_H + _TOP
_S9_WIDTH_IN = _W_PT / 72.0
_S9_HEIGHT_IN = _H_PT / 72.0
_TITLE_DY = 12.00  # title-row center above the top of panel (a)

_CELL_FS_A = 7.40
_CELL_FS_B = 7.00
_OCC_LIMIT_A = 0.82
_OCC_LIMIT_B = 0.86
_Y_TICK_FS = 7.0
_Y_TICK_PAD = 4.0
_X_TICK_FS = 7.2
_CBAR_TICK_FS = 6.9
_CBAR_LABEL_FS = 7.0
_BORDER_FACE = "#152c40"
_CELL_FONT_A = "Liberation Sans"
_DELTA_FONT = "Liberation Sans Narrow"
_TICK_FONT = "Liberation Sans"
_DPI = 300
_KEY_SIDE = 8.0


def _matrix_origins() -> list[float]:
    """Left edge of each 4-column matrix, in points."""
    origins: list[float] = []
    x = _LEFT
    for index in range(5):
        origins.append(x)
        x += _MAT_W
        if index < 3:
            x += _GUTTER
        elif index == 3:
            x += _FULL_GAP
    return origins


_XS = _matrix_origins()
_FULL_RIGHT = _XS[4] + _MAT_W
_CBAR_X = _FULL_RIGHT + _CBAR_GAP


def format_delta_s9(delta: Decimal) -> str:
    """Two-decimal ΔF1 with leading zero and typographic minus."""
    quantized = delta.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantized == 0:
        return "0.00"
    if quantized > 0:
        return f"+{quantized:.2f}"
    return f"{_MINUS}{abs(quantized):.2f}"


def _assert_equal_slope_truncation() -> None:
    def u(x: float) -> float:
        return (x + 0.20) / 0.26

    def t(x: float) -> float:
        return 0.65 * u(x)

    assert abs(t(-0.20) - 0.00) < 1e-12
    assert abs(t(0.00) - 0.50) < 1e-12
    assert abs(t(+0.06) - 0.65) < 1e-12
    assert abs(t(-0.06) - 0.35) < 1e-12
    assert abs(abs(t(+0.06) - 0.50) - abs(t(-0.06) - 0.50)) < 1e-12
    for x in (-0.20, -0.06, 0.0, 0.06):
        assert abs(t(x) - (2.5 * x + 0.50)) < 1e-12
    logger.info(
        "Equal-slope RdBu truncation OK: t(-0.20)=0.00, t(0)=0.50, "
        "t(+0.06)=0.65, t(-0.06)=0.35"
    )


def build_truncated_rdbu() -> tuple[LinearSegmentedColormap, Normalize]:
    _assert_equal_slope_truncation()
    colors = plt.cm.RdBu(np.linspace(0.0, _RDBU_HI, 256))
    cmap = LinearSegmentedColormap.from_list("RdBu_trunc", colors)
    norm = Normalize(vmin=_DELTA_VMIN, vmax=_DELTA_VMAX)
    mid = cmap(norm(0.0))
    white_ref = plt.cm.RdBu(0.50)
    assert np.allclose(mid[:3], white_ref[:3], atol=0.02), mid
    return cmap, norm


def _relative_luminance(rgb: tuple[float, ...]) -> float:
    def _linear(channel: float) -> float:
        value = float(channel)
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = (_linear(channel) for channel in rgb[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast_ratio(luminance: float, ink_rgb: tuple[float, float, float]) -> float:
    ink_l = _relative_luminance(ink_rgb)
    lighter = max(luminance, ink_l)
    darker = min(luminance, ink_l)
    return (lighter + 0.05) / (darker + 0.05)


def wcag_ink(rgba: tuple[float, ...]) -> tuple[str, float, float]:
    luminance = _relative_luminance(rgba[:3])
    contrast_dark = _contrast_ratio(luminance, (0x22 / 255.0, 0x22 / 255.0, 0x22 / 255.0))
    contrast_light = _contrast_ratio(luminance, (1.0, 1.0, 1.0))
    if contrast_light > contrast_dark:
        return "#ffffff", contrast_dark, contrast_light
    return _INK, contrast_dark, contrast_light


def _px_to_pt(px: float, dpi: float) -> float:
    return float(px) / float(dpi) * 72.0


def _gap_h(left: Bbox, right: Bbox) -> float:
    """Horizontal gap in pixels (positive => separated)."""
    return float(right.x0 - left.x1)


def _gap_v(lower: Bbox, upper: Bbox) -> float:
    """Vertical gap in pixels (positive => separated)."""
    return float(upper.y0 - lower.y1)


class FigureS9(PhaseMapFigure):
    """Figure S9 builder with CSF typographic and perceptual refinements."""

    def __init__(self, data=None, style=None) -> None:
        super().__init__(data=data, style=style)
        self._delta_cmap, self._delta_norm = build_truncated_rdbu()
        self._wcag_a: list[float] = []
        self._wcag_b: list[float] = []
        self._panel_axes: dict[str, object] = {}
        self._heatmap_axes_a: list = []
        self._heatmap_axes_b: list = []
        self._cax_a = None
        self._cax_b = None
        self._border_masks: dict[str, np.ndarray] = {}
        self._letter_artists: dict[str, object] = {}
        self._n_artists: dict[str, object] = {}
        self._title_artists: dict[str, object] = {}
        self._cbar_label_artists: dict[str, object] = {}
        self._border_key = None
        self._xlabel_artist = None

    def _rect(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> list[float]:
        """Figure-fraction rectangle from a point budget."""
        return [x_pt / _W_PT, y_pt / _H_PT, w_pt / _W_PT, h_pt / _H_PT]

    def _delta_matrix(self, view: str) -> tuple[np.ndarray, list[list[str]]]:
        values = np.zeros((len(_N_DISPLAY), len(_SNR_DISPLAY)), dtype=float)
        texts: list[list[str]] = []
        for i, n in enumerate(_N_DISPLAY):
            row_text: list[str] = []
            for j, snr in enumerate(_SNR_DISPLAY):
                lr = self.data.phase_cell(n, snr, view, _LR)
                rf = self.data.phase_cell(n, snr, view, _RF)
                exact = exact_signed_delta(lr.macro_f1, rf.macro_f1)
                values[i, j] = float(exact)
                row_text.append(format_delta_s9(exact))
            texts.append(row_text)
        return values, texts

    def build_supplement(self) -> plt.Figure:
        """Return the refined two-panel Figure S9."""
        self._apply_style()
        fig = plt.figure(figsize=(_S9_WIDTH_IN, _S9_HEIGHT_IN), dpi=_DPI)
        fig.patch.set_facecolor("white")
        self._draw_f1_row_s9(fig)
        self._draw_delta_row_s9(fig)
        self._place_colorbars(fig)
        self._place_panel_letters(fig)
        self._paint_border_key(fig)
        self._anchor_margin_artists(fig)
        logger.info(
            "Built Figure S9 at %.3f x %.3f in | w_cell=%.2f h_cell=%.2f "
            "H_mat=%.2f gap=%.2f H=%.2f pt",
            _S9_WIDTH_IN,
            _S9_HEIGHT_IN,
            _W_CELL,
            _H_CELL,
            _MAT_H,
            _PANEL_GAP,
            _H_PT,
        )
        return fig

    def _place_colorbars(self, fig: plt.Figure) -> None:
        """Absolute colorbars sharing identical left/width in both panels."""
        cax_a = fig.add_axes(self._rect(_CBAR_X, _Y_A, _CBAR_W, _MAT_H))
        cax_a.set_gid("supp-phase-colorbar")
        self._paint_colorbar_s9(
            cax_a,
            _F1_CMAP,
            _F1_NORM,
            (_F1_VMIN, 0.50, 0.80, _F1_VMAX),
            ("0.25", "0.50", "0.80", "1"),
            "Macro-F1",
            panel="a",
        )
        self._cax_a = cax_a

        cax_b = fig.add_axes(self._rect(_CBAR_X, _Y_B, _CBAR_W, _MAT_H))
        cax_b.set_gid("supp-delta-colorbar")
        self._paint_colorbar_s9(
            cax_b,
            self._delta_cmap,
            self._delta_norm,
            (_DELTA_VMIN, -0.10, 0.0, _DELTA_VMAX),
            (f"{_MINUS}0.20", f"{_MINUS}0.10", "0.00", "+0.06"),
            r"$\Delta$F1",
            panel="b",
            delta_ticks=True,
        )
        self._cax_b = cax_b

    def _iter_cell_labels(self, axes: list):
        """Yield (text, cell_width_px) for numeric heatmap cell labels."""
        cell_re = re.compile(r"^[+\u2212-]?\d\.\d{2}$")
        for ax in axes:
            origin = ax.transData.transform((0.0, 0.0))
            one_right = ax.transData.transform((1.0, 0.0))
            cell_w = abs(float(one_right[0] - origin[0]))
            for text in ax.texts:
                label = text.get_text()
                if not label or not cell_re.match(label):
                    continue
                if text.get_transform() is not ax.transData:
                    continue
                xd, yd = text.get_position()
                j = int(round(float(xd)))
                i = int(round(float(yd)))
                if not (0 <= j < 4 and 0 <= i < 3):
                    continue
                if abs(float(xd) - j) > 0.05 or abs(float(yd) - i) > 0.05:
                    continue
                yield text, cell_w

    def _fit_cell_fonts(self, fig: plt.Figure) -> tuple[float, float]:
        """Raise/lower cell fonts to the max size under occupancy caps.

        Agg glyph metrics are quantized, so occupancy is not monotone in
        fontsize — scan high→low in 0.05 pt steps instead of binary search.
        """
        global _CELL_FS_A, _CELL_FS_B
        fig.canvas.draw()

        def _occupancy(axes: list) -> float:
            fig.canvas.draw()
            renderer_i = fig.canvas.get_renderer()
            worst = 0.0
            for text, cell_w in self._iter_cell_labels(axes):
                worst = max(worst, text.get_window_extent(renderer_i).width / cell_w)
            return worst

        def _max_fs(axes: list, limit: float, lo: float, hi: float) -> float:
            best = lo
            fs = hi
            while fs + 1e-9 >= lo:
                for text, _cell_w in self._iter_cell_labels(axes):
                    text.set_fontsize(fs)
                if _occupancy(axes) <= limit + 1e-9:
                    best = fs
                    break
                fs = round(fs - 0.05, 2)
            for text, _cell_w in self._iter_cell_labels(axes):
                text.set_fontsize(best)
            return best

        # Panel (a): 7.2–7.6 pt at ≤82%. Panel (b): 6.8–7.1 pt at ≤86%.
        fs_a = _max_fs(self._heatmap_axes_a, _OCC_LIMIT_A, 7.20, 7.60)
        fs_b = _max_fs(self._heatmap_axes_b, _OCC_LIMIT_B, 6.80, 7.10)
        _CELL_FS_A = float(f"{fs_a:.2f}")
        _CELL_FS_B = float(f"{fs_b:.2f}")
        for text, _cell_w in self._iter_cell_labels(self._heatmap_axes_a):
            text.set_fontsize(_CELL_FS_A)
        for text, _cell_w in self._iter_cell_labels(self._heatmap_axes_b):
            text.set_fontsize(_CELL_FS_B)
        fig.canvas.draw()
        logger.info(
            "Fitted cell fonts: (a)=%.2f pt (≤%.0f%%); (b)=%.2f pt (≤%.0f%%)",
            _CELL_FS_A,
            100 * _OCC_LIMIT_A,
            _CELL_FS_B,
            100 * _OCC_LIMIT_B,
        )
        return _CELL_FS_A, _CELL_FS_B

    def save_supplement(self, path: Path, preview_png: Path | None = None) -> dict:
        """Write the vector PDF after geometry asserts; return the audit report."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure = self.build_supplement()
        report: dict = {}
        try:
            self._fit_cell_fonts(figure)
            report = self.assert_geometry(figure)
            figure.savefig(
                path,
                format="pdf",
                bbox_inches=None,
                pad_inches=0.0,
                facecolor="white",
                dpi=_DPI,
            )
            if preview_png is not None:
                preview_png = Path(preview_png)
                figure.savefig(
                    preview_png,
                    format="png",
                    bbox_inches=None,
                    pad_inches=0.0,
                    facecolor="white",
                    dpi=300,
                )
                logger.info("Wrote preview %s", preview_png)
        finally:
            plt.close(figure)
        logger.info("Wrote %s", path)
        return report

    def assert_cell_label_fit(self, fig: plt.Figure) -> dict[str, float]:
        """Assert widest cell labels fit with CSF lateral margin."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        report: dict[str, float] = {}

        def _scan(axes: list, panel: str, bordered: dict[str, np.ndarray] | None) -> float:
            max_frac = 0.0
            max_bordered = 0.0
            cell_re = re.compile(r"^[+\u2212-]?\d\.\d{2}$")
            for ax in axes:
                view = (ax.get_gid() or "").rsplit("-", 1)[-1]
                origin = ax.transData.transform((0.0, 0.0))
                one_right = ax.transData.transform((1.0, 0.0))
                cell_w = abs(float(one_right[0] - origin[0]))
                assert cell_w > 1.0
                mask = None if bordered is None else bordered.get(view)
                for text in ax.texts:
                    label = text.get_text()
                    if not label or not cell_re.match(label):
                        continue
                    if text.get_transform() is not ax.transData:
                        continue
                    xd, yd = text.get_position()
                    j = int(round(float(xd)))
                    i = int(round(float(yd)))
                    if not (0 <= j < 4 and 0 <= i < 3):
                        continue
                    if abs(float(xd) - j) > 0.05 or abs(float(yd) - i) > 0.05:
                        continue
                    width = text.get_window_extent(renderer).width
                    frac = width / cell_w
                    max_frac = max(max_frac, frac)
                    is_border = bool(mask[i, j]) if mask is not None else False
                    # Panel (a): hard cap 82% on every cell (bordered or not).
                    # Panel (b): hard cap 86%.
                    limit = _OCC_LIMIT_A if panel == "a" else _OCC_LIMIT_B
                    assert frac <= limit + 1e-9, (
                        f"panel {panel} {view} cell ({i},{j}) label {label!r} "
                        f"occupies {100 * frac:.1f}% > {100 * limit:.0f}%"
                    )
                    if is_border:
                        max_bordered = max(max_bordered, frac)
            report[f"{panel}_max_frac"] = max_frac
            if bordered is not None:
                report[f"{panel}_max_bordered_frac"] = max_bordered
            return max_frac

        frac_a = _scan(self._heatmap_axes_a, "a", self._border_masks)
        frac_b = _scan(self._heatmap_axes_b, "b", None)
        report["figsize_width_in"] = float(fig.get_size_inches()[0])
        logger.info(
            "Cell-fit (a): max occupancy=%.1f%% (bordered max=%.1f%%)",
            100 * frac_a,
            100 * report.get("a_max_bordered_frac", 0.0),
        )
        logger.info("Cell-fit (b): max occupancy=%.1f%%", 100 * frac_b)
        return report

    def assert_geometry(self, fig: plt.Figure) -> dict[str, float]:
        """Mandatory bbox asserts: no clipping, no overlaps, occupancy, WCAG."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        dpi = float(fig.dpi)
        width_px = _W_PT / 72.0 * dpi
        height_px = _H_PT / 72.0 * dpi
        margin_px = 1.5
        report = self.assert_cell_label_fit(fig)

        def _bbox(artist) -> Bbox:
            return artist.get_window_extent(renderer).expanded(1.0, 1.0)

        def _inside(bb: Bbox, name: str) -> None:
            assert bb.x0 >= margin_px - 1e-6, f"{name} clips left ({bb.x0:.2f})"
            assert bb.y0 >= margin_px - 1e-6, f"{name} clips bottom ({bb.y0:.2f})"
            assert bb.x1 <= width_px - margin_px + 1e-6, (
                f"{name} clips right ({bb.x1:.2f} > {width_px - margin_px:.2f})"
            )
            assert bb.y1 <= height_px - margin_px + 1e-6, (
                f"{name} clips top ({bb.y1:.2f} > {height_px - margin_px:.2f})"
            )

        # --- collect named artists ---
        named: dict[str, Bbox] = {}
        for key, artist in self._letter_artists.items():
            named[f"letter_{key}"] = _bbox(artist)
            _inside(named[f"letter_{key}"], f"letter ({key})")

        for panel, artist in self._n_artists.items():
            named[f"ylabel_N_{panel}"] = _bbox(artist)
            _inside(named[f"ylabel_N_{panel}"], f"N ({panel})")
        for view, artist in self._title_artists.items():
            named[f"title_{view}"] = _bbox(artist)
            _inside(named[f"title_{view}"], f"title {view}")

        for panel, axes in (("a", self._heatmap_axes_a), ("b", self._heatmap_axes_b)):
            for ax in axes:
                gid = ax.get_gid() or panel
                if panel == "a" and ax is axes[0]:
                    for tick in ax.get_yticklabels():
                        if tick.get_text():
                            named[f"ytick_{panel}_{tick.get_text()}"] = _bbox(tick)
                            _inside(named[f"ytick_{panel}_{tick.get_text()}"], f"ytick {tick.get_text()}")
                if panel == "b" and ax is axes[0]:
                    for tick in ax.get_yticklabels():
                        if tick.get_text():
                            named[f"ytick_{panel}_{tick.get_text()}"] = _bbox(tick)
                            _inside(named[f"ytick_{panel}_{tick.get_text()}"], f"ytick {tick.get_text()}")
                if panel == "b":
                    for tick in ax.get_xticklabels():
                        if tick.get_text():
                            key = f"xtick_{gid}_{tick.get_text()}"
                            named[key] = _bbox(tick)
                            _inside(named[key], f"xtick {tick.get_text()}")

        if self._xlabel_artist is not None:
            named["xlabel_snr"] = _bbox(self._xlabel_artist)
            _inside(named["xlabel_snr"], "SNR (dB)")

        for panel, cax in (("a", self._cax_a), ("b", self._cax_b)):
            assert cax is not None
            label = self._cbar_label_artists[panel]
            named[f"cbar_label_{panel}"] = _bbox(label)
            _inside(named[f"cbar_label_{panel}"], label.get_text())
            for tick in cax.get_yticklabels():
                if not tick.get_text():
                    continue
                key = f"cbar_tick_{panel}_{tick.get_text()}"
                named[key] = _bbox(tick)
                _inside(named[key], f"cbar tick {tick.get_text()}")

        assert self._border_key is not None
        named["border_key"] = _bbox(self._border_key)
        _inside(named["border_key"], "border key ≥0.80")

        # --- zero overlap: colorbar ticks vs rotated labels ---
        min_gap_px = 2.0 / 72.0 * dpi  # 2 pt
        for panel, widest in (("a", "0.80"), ("b", f"{_MINUS}0.20")):
            # Also check +0.06 on panel b
            tick_keys = [k for k in named if k.startswith(f"cbar_tick_{panel}_")]
            label_bb = named[f"cbar_label_{panel}"]
            for key in tick_keys:
                gap = _gap_h(named[key], label_bb)
                gap_pt = _px_to_pt(gap, dpi)
                assert gap >= min_gap_px - 1e-6, (
                    f"{key} overlaps {panel} colorbar label (gap={gap_pt:.2f} pt)"
                )
                report[f"gap_{key}_to_label_pt"] = gap_pt
            widest_key = f"cbar_tick_{panel}_{widest}"
            report[f"right_clear_{widest_key}_pt"] = _px_to_pt(
                width_px - named[widest_key].x1, dpi
            )

        label_right_a = _px_to_pt(width_px - named["cbar_label_a"].x1, dpi)
        label_right_b = _px_to_pt(width_px - named["cbar_label_b"].x1, dpi)
        assert label_right_a >= 2.0 - 0.05, f"Macro-F1 right margin {label_right_a:.2f} pt"
        assert label_right_b >= 2.0 - 0.05, f"ΔF1 right margin {label_right_b:.2f} pt"
        report["macro_f1_right_margin_pt"] = label_right_a
        report["delta_f1_right_margin_pt"] = label_right_b

        # Shared x of rotated labels (centers within 0.4 pt).
        mid_a = 0.5 * (named["cbar_label_a"].x0 + named["cbar_label_a"].x1)
        mid_b = 0.5 * (named["cbar_label_b"].x0 + named["cbar_label_b"].x1)
        align_pt = abs(_px_to_pt(mid_a - mid_b, dpi))
        assert align_pt <= 0.4, f"colorbar labels misaligned by {align_pt:.2f} pt"
        report["cbar_label_align_pt"] = align_pt

        # --- border key vs tick "1" and vs Full ---
        tick1 = named["cbar_tick_a_1"]
        key_bb = named["border_key"]
        gap_key = _gap_v(tick1, key_bb)
        gap_key_pt = _px_to_pt(gap_key, dpi)
        assert gap_key_pt >= 3.5 - 0.05, (
            f"border key overlaps tick 1 (gap={gap_key_pt:.2f} pt)"
        )
        report["gap_border_key_to_tick1_pt"] = gap_key_pt

        full_title = named["title_full"]
        gap_full = _gap_h(full_title, key_bb)
        gap_full_pt = _px_to_pt(gap_full, dpi)
        assert gap_full_pt >= 4.0 - 0.05, (
            f"border key overlaps Full (gap={gap_full_pt:.2f} pt)"
        )
        report["gap_border_key_to_full_pt"] = gap_full_pt
        title_top = max(named[k].y1 for k in named if k.startswith("title_"))
        letter_top = named["letter_a"].y1
        over_pt = _px_to_pt(key_bb.y1 - max(title_top, letter_top), dpi)
        assert over_pt <= 2.0 + 0.05, (
            f"border key rises {over_pt:.2f} pt above the title row"
        )
        report["key_above_title_row_pt"] = over_pt

        # --- N vs y-tick numerals and panel letters ---
        for panel in ("a", "b"):
            n_bb = named[f"ylabel_N_{panel}"]
            for n_val in ("1500", "1000", "500"):
                t_bb = named[f"ytick_{panel}_{n_val}"]
                gap = _gap_h(n_bb, t_bb)
                gap_pt = _px_to_pt(gap, dpi)
                assert gap_pt >= 2.0 - 0.05, (
                    f"N overlaps {n_val} on panel {panel} (gap={gap_pt:.2f} pt)"
                )
                report[f"gap_N_to_{n_val}_{panel}_pt"] = gap_pt
            letter_bb = named[f"letter_{panel}"]
            # Letter sits above the row; ensure it does not hit N horizontally
            # when vertically overlapping the top of the panel.
            if letter_bb.y0 < n_bb.y1 and letter_bb.y1 > n_bb.y0:
                gap = _gap_h(letter_bb, n_bb)
                # letter is to the left of N
                if letter_bb.x1 <= n_bb.x0:
                    gap = _gap_h(letter_bb, n_bb)
                else:
                    gap = min(_gap_h(letter_bb, n_bb), _gap_h(n_bb, letter_bb))
                gap_pt = _px_to_pt(gap, dpi)
                assert gap_pt >= 2.0 - 0.05 or not letter_bb.overlaps(n_bb), (
                    f"panel letter ({panel}) overlaps N (gap={gap_pt:.2f} pt)"
                )
                report[f"gap_letter_to_N_{panel}_pt"] = gap_pt

        # --- WCAG ---
        if self._wcag_a:
            report["wcag_min_a"] = float(min(self._wcag_a))
            assert report["wcag_min_a"] >= 4.4 - 1e-9
        if self._wcag_b:
            report["wcag_min_b"] = float(min(self._wcag_b))
            assert report["wcag_min_b"] >= 4.4 - 1e-9

        # Inter-panel gap: bottom of (a) matrices to top of (b) matrices.
        bottom_a = min(ax.get_window_extent(renderer).y0 for ax in self._heatmap_axes_a)
        top_b = max(ax.get_window_extent(renderer).y1 for ax in self._heatmap_axes_b)
        gap_panels = _px_to_pt(bottom_a - top_b, dpi)
        assert 22.0 - 0.05 <= gap_panels <= 30.0 + 0.05, (
            f"inter-panel gap {gap_panels:.2f} pt outside [22, 30]"
        )
        report["interpanel_gap_pt"] = gap_panels

        letter_b = named["letter_b"]
        tick500 = named["ytick_a_500"]
        gap_letter_tick = _px_to_pt(tick500.y0 - letter_b.y1, dpi)
        assert gap_letter_tick >= 5.0 - 0.05, (
            f"(b) collides with 500 (gap={gap_letter_tick:.2f} pt)"
        )
        report["gap_letter_b_to_500_pt"] = gap_letter_tick
        gap_letter_mat = _px_to_pt(letter_b.y0 - top_b, dpi)
        assert gap_letter_mat >= 5.0 - 0.05, (
            f"(b) collides with panel (b) (gap={gap_letter_mat:.2f} pt)"
        )
        report["gap_letter_b_to_matrix_pt"] = gap_letter_mat

        report["eff_fs_a_pt"] = float(_CELL_FS_A)
        report["eff_fs_b_pt"] = float(_CELL_FS_B)
        report["w_cell_pt"] = float(_W_CELL)
        report["h_cell_pt"] = float(_H_CELL)
        report["h_mat_pt"] = float(_MAT_H)
        report["mediabox_h_pt"] = float(_H_PT)
        report["left_margin_pt"] = float(_LEFT)
        logger.info(
            "Geometry OK: w=%.2f h=%.2f Hmat=%.2f gap=%.2f; "
            "key↔tick1=%.2f pt; occ (a)=%.1f%% (b)=%.1f%%; "
            "fonts (a)=%.2f (b)=%.2f pt; WCAG (a)=%.2f (b)=%.2f",
            report["w_cell_pt"],
            report["h_cell_pt"],
            report["h_mat_pt"],
            report["interpanel_gap_pt"],
            report["gap_border_key_to_tick1_pt"],
            100 * report["a_max_frac"],
            100 * report["b_max_frac"],
            report["eff_fs_a_pt"],
            report["eff_fs_b_pt"],
            report.get("wcag_min_a", float("nan")),
            report.get("wcag_min_b", float("nan")),
        )
        return report

    def _fig_text(self, fig: plt.Figure, x_pt: float, y_pt: float, text: str, **kwargs):
        return fig.text(
            x_pt / _W_PT,
            y_pt / _H_PT,
            text,
            transform=fig.transFigure,
            clip_on=False,
            **kwargs,
        )

    def _place_panel_letters(self, fig: plt.Figure) -> None:
        """(a) shares the title row; (b) sits in the inter-panel band. Same x."""
        title_y = _Y_A + _MAT_H + _TITLE_DY
        letter_b_y = _Y_B + _MAT_H + 7.0
        for key, letter, y_pt, va in (
            ("a", "(a)", title_y, "center"),
            ("b", "(b)", letter_b_y, "bottom"),
        ):
            self._letter_artists[key] = self._fig_text(
                fig,
                2.0,
                y_pt,
                letter,
                fontsize=8.5,
                fontweight="bold",
                ha="left",
                va=va,
                color=_INK,
                zorder=10,
            )

    def _anchor_margin_artists(self, fig: plt.Figure) -> None:
        """Pin N to a 2 pt left inset and share one x for the rotated labels."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        dpi = float(fig.dpi)

        for panel, artist in self._n_artists.items():
            bb = artist.get_window_extent(renderer)
            dx_pt = 2.0 - _px_to_pt(bb.x0, dpi)
            x_pt, y_pt = artist.get_position()
            artist.set_position(((x_pt * _W_PT + dx_pt) / _W_PT, y_pt))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Pull 1500/1000 toward N until the air is ~3.7 pt; 500 stays wider.
        n_right = self._n_artists["a"].get_window_extent(renderer).x1
        tick_1500 = next(
            tick
            for tick in self._heatmap_axes_a[0].get_yticklabels()
            if tick.get_text() == "1500"
        )
        gap_now = _px_to_pt(tick_1500.get_window_extent(renderer).x0 - n_right, dpi)
        pad = _Y_TICK_PAD + max(0.0, gap_now - 3.70)
        for axes in (self._heatmap_axes_a, self._heatmap_axes_b):
            axes[0].tick_params(axis="y", pad=pad)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        n_left = self._n_artists["a"].get_window_extent(renderer).x0
        for artist in self._letter_artists.values():
            x_pt, y_pt = artist.get_position()
            artist.set_position((_px_to_pt(n_left, dpi) / _W_PT, y_pt))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [self._cbar_label_artists["a"], self._cbar_label_artists["b"]]
        widths = [lab.get_window_extent(renderer).width for lab in labels]
        width_px = _W_PT / 72.0 * dpi
        target_right = width_px - (2.15 / 72.0 * dpi)
        target_cx = target_right - 0.5 * max(widths)
        for lab in labels:
            _x, y_pt = lab.get_position()
            lab.set_position((target_cx / width_px, y_pt))

    def _phase_matrix_displayed_envelope(
        self, view: str, model: str
    ) -> tuple[np.ndarray, list[list[str]], np.ndarray]:
        values = np.zeros((len(_N_DISPLAY), len(_SNR_DISPLAY)), dtype=float)
        texts: list[list[str]] = []
        mask = np.zeros_like(values, dtype=bool)
        for i, n in enumerate(_N_DISPLAY):
            row_text: list[str] = []
            for j, snr in enumerate(_SNR_DISPLAY):
                cell = self.data.phase_cell(n, snr, view, model)
                values[i, j] = cell.value
                printed = format_macro_f1_cell(cell.macro_f1)
                row_text.append(printed)
                mask[i, j] = Decimal(printed) >= _ENVELOPE_2DP
            texts.append(row_text)
        return values, texts, mask

    def _draw_f1_row_s9(self, fig: plt.Figure) -> None:
        axes = []
        title_y = _Y_A + _MAT_H + _TITLE_DY
        for col, view in enumerate(_PHASE_VIEWS):
            ax = fig.add_axes(self._rect(_XS[col], _Y_A, _MAT_W, _MAT_H))
            ax.set_gid(f"supp-phase-{_LR}-{view}")
            values, texts, mask = self._phase_matrix_displayed_envelope(view, _LR)
            self._border_masks[view] = mask
            self._paint_heatmap_s9(
                ax,
                values,
                texts,
                mask,
                _F1_CMAP,
                _F1_NORM,
                outline=True,
                fontsize=_CELL_FS_A,
                panel="a",
            )
            self._decorate_heatmap_s9(ax, show_y=col == 0, show_x=False, panel="a")
            self._title_artists[view] = self._fig_text(
                fig,
                _XS[col] + 0.5 * _MAT_W,
                title_y,
                view_name(view),
                fontsize=8.0,
                ha="center",
                va="center",
                color=view_color(view),
                zorder=8,
            )
            axes.append(ax)
        self._panel_axes["a"] = axes[0]
        self._heatmap_axes_a = axes

    def _draw_delta_row_s9(self, fig: plt.Figure) -> None:
        matrices = [self._delta_matrix(view) for view in _PHASE_VIEWS]
        flat = np.concatenate([values.ravel() for values, _texts in matrices])
        assert flat.min() >= _DELTA_VMIN - 1e-9, flat.min()
        assert flat.max() <= _DELTA_VMAX + 1e-9, flat.max()
        axes = []
        for col, (view, (values, texts)) in enumerate(zip(_PHASE_VIEWS, matrices, strict=True)):
            ax = fig.add_axes(self._rect(_XS[col], _Y_B, _MAT_W, _MAT_H))
            ax.set_gid(f"supp-delta-{view}")
            self._paint_heatmap_s9(
                ax,
                values,
                texts,
                None,
                self._delta_cmap,
                self._delta_norm,
                outline=False,
                fontsize=_CELL_FS_B,
                panel="b",
            )
            self._decorate_heatmap_s9(ax, show_y=col == 0, show_x=True, panel="b")
            axes.append(ax)
        center_x = 0.5 * (_XS[0] + _XS[4] + _MAT_W)
        self._xlabel_artist = self._fig_text(
            fig,
            center_x,
            3.2,
            "SNR (dB)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=_INK,
            zorder=6,
        )
        self._panel_axes["b"] = axes[0]
        self._heatmap_axes_b = axes

    def _decorate_heatmap_s9(
        self, ax: plt.Axes, *, show_y: bool, show_x: bool, panel: str
    ) -> None:
        ax.set_xticks(list(range(len(_SNR_DISPLAY))))
        ax.set_yticks(list(range(len(_N_DISPLAY))))
        ax.set_xticklabels([snr_label(snr) for snr in _SNR_DISPLAY], fontfamily=_TICK_FONT)
        ax.set_yticklabels([str(n) for n in _N_DISPLAY], fontfamily=_TICK_FONT)
        ax.tick_params(
            axis="x",
            which="both",
            length=0,
            labelsize=_X_TICK_FS,
            pad=2.0,
            colors=_INK,
            labelbottom=show_x,
        )
        ax.tick_params(
            axis="y",
            which="both",
            length=0,
            labelsize=_Y_TICK_FS,
            pad=_Y_TICK_PAD,
            colors=_INK,
            labelleft=show_y,
        )
        if show_y:
            y_pt = (_Y_A if panel == "a" else _Y_B) + 0.5 * _MAT_H
            self._n_artists[panel] = ax.figure.text(
                6.0 / _W_PT,
                y_pt / _H_PT,
                "N",
                fontsize=8.0,
                color=_INK,
                rotation=90,
                ha="center",
                va="center",
                fontfamily=_TICK_FONT,
                clip_on=False,
                zorder=6,
            )
        if not show_x:
            ax.tick_params(axis="x", labelbottom=False)

    def _paint_heatmap_s9(
        self,
        ax: plt.Axes,
        values: np.ndarray,
        texts: list[list[str]],
        mask: np.ndarray | None,
        cmap,
        norm: Normalize,
        *,
        outline: bool,
        fontsize: float,
        panel: str,
    ) -> None:
        rows, cols = values.shape
        for i in range(rows):
            for j in range(cols):
                rgba = tuple(float(c) for c in cmap(norm(float(values[i, j]))))
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        facecolor=rgba,
                        edgecolor="white",
                        linewidth=0.7,
                        zorder=1,
                    )
                )
                ink, c_dark, c_light = wcag_ink(rgba)
                chosen = max(c_dark, c_light)
                if panel == "a":
                    self._wcag_a.append(chosen)
                else:
                    self._wcag_b.append(chosen)
                text_kwargs = {
                    "ha": "center",
                    "va": "center",
                    "fontsize": fontsize,
                    "fontweight": "normal",
                    "color": ink,
                    "zorder": 5,
                    "clip_on": False,
                    "fontfamily": _DELTA_FONT if panel == "b" else _CELL_FONT_A,
                }
                ax.text(j, i, texts[i][j], **text_kwargs)
        if outline and mask is not None:
            segments = envelope_segments(mask)
            if segments:
                white = LineCollection(
                    segments,
                    colors="white",
                    linewidths=3.6,
                    zorder=4,
                    capstyle="projecting",
                    joinstyle="miter",
                )
                white.set_clip_on(False)
                ax.add_collection(white)
                black = LineCollection(
                    segments,
                    colors=_BORDER_INK,
                    linewidths=1.15,
                    zorder=6,
                    capstyle="projecting",
                    joinstyle="miter",
                )
                black.set_clip_on(False)
                ax.add_collection(black)
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_aspect("auto")
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(False)

    def _paint_colorbar_s9(
        self,
        ax: plt.Axes,
        cmap,
        norm: Normalize,
        ticks: tuple[float, ...],
        ticklabels: tuple[str, ...],
        label: str,
        *,
        panel: str,
        delta_ticks: bool = False,
    ) -> None:
        steps = 96
        vmin = float(norm.vmin)
        vmax = float(norm.vmax)
        span = vmax - vmin
        for step in range(steps):
            start = step / steps
            end = (step + 1) / steps
            value = vmin + ((start + end) / 2.0) * span
            color = cmap(norm(value))
            ax.add_patch(
                Rectangle(
                    (0.0, start),
                    1.0,
                    (end - start) + 1.0 / steps,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.0,
                    zorder=1,
                )
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([])
        ax.set_yticks([(float(tick) - vmin) / span for tick in ticks])
        ax.set_yticklabels(list(ticklabels))
        font = _TICK_FONT if delta_ticks else _TICK_FONT
        for tick_label in ax.get_yticklabels():
            tick_label.set_fontfamily(font)
        ax.yaxis.tick_right()
        ax.tick_params(
            axis="y",
            labelsize=_CBAR_TICK_FS,
            length=2.0,
            width=0.4,
            colors=_INK,
            pad=2.5,
        )
        ax.tick_params(axis="x", length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.45)
        y_pt = (_Y_A if panel == "a" else _Y_B) + 0.5 * _MAT_H
        self._cbar_label_artists[panel] = ax.figure.text(
            450.0 / _W_PT,
            y_pt / _H_PT,
            label,
            fontsize=_CBAR_LABEL_FS,
            color=_INK,
            rotation=90,
            ha="center",
            va="center",
            clip_on=False,
            zorder=6,
        )

    def _paint_border_key(self, fig: plt.Figure) -> None:
        """1:1 8 pt double-border swatch, centered on the title row over (a)."""
        side = _KEY_SIDE
        area = DrawingArea(side, side, 0, 0)
        pad = 1.05
        area.add_artist(
            Rectangle(
                (pad, pad),
                side - 2 * pad,
                side - 2 * pad,
                facecolor=_BORDER_FACE,
                edgecolor="white",
                linewidth=2.4,
                joinstyle="miter",
            )
        )
        area.add_artist(
            Rectangle(
                (pad, pad),
                side - 2 * pad,
                side - 2 * pad,
                facecolor="none",
                edgecolor=_BORDER_INK,
                linewidth=1.0,
                joinstyle="miter",
            )
        )
        label = TextArea(
            r"$\geq 0.80$",
            textprops={"color": _INK, "fontsize": 7.0, "va": "center"},
        )
        pack = HPacker(children=[area, label], align="center", pad=0, sep=3.0)
        anchor_x = (_CBAR_X + 0.5 * _CBAR_W) / _W_PT
        anchor_y = (_Y_A + _MAT_H + _TITLE_DY) / _H_PT
        box = AnnotationBbox(
            pack,
            (anchor_x, anchor_y),
            xycoords=fig.transFigure,
            frameon=False,
            box_alignment=(0.5, 0.5),
            pad=0.0,
            annotation_clip=False,
            zorder=12,
        )
        fig.add_artist(box)
        self._border_key = box
        assert abs(area.width - area.height) < 1e-9
        logger.info("Border key: 1:1 swatch %gpt on the family-title row", side)


def _wcag_boundary_report(figure: FigureS9) -> list[str]:
    lines: list[str] = []
    data = figure.data
    cmap, norm = figure._delta_cmap, figure._delta_norm
    for probe in (-0.20, -0.14, -0.11, -0.10, 0.05, 0.06):
        rgba = tuple(float(c) for c in cmap(norm(probe)))
        ink, c_dark, c_light = wcag_ink(rgba)
        lines.append(
            f"WCAG (b) ΔF1={format_delta_s9(Decimal(str(probe)))}: "
            f"ink={ink} contrast={max(c_dark, c_light):.2f}"
        )
    if figure._wcag_a:
        lines.append(f"WCAG panel (a): min contrast={min(figure._wcag_a):.2f}")
    if figure._wcag_b:
        lines.append(f"WCAG panel (b): min contrast={min(figure._wcag_b):.2f}")
    return lines


def _pdf_audit(path: Path) -> list[str]:
    raw = path.read_bytes()
    lines = [f"PDF magic={raw[:8]!r}"]
    lines.append(f"Type3 fonts={len(re.findall(rb'/Subtype\s*/Type3', raw))}")
    lines.append(f"Raster XObject={'yes' if b'/Subtype /Image' in raw else 'no'}")
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    if match:
        width = float(match.group(1))
        height = float(match.group(2))
        lines.append(
            f"MediaBox={width:.2f}x{height:.2f} pt "
            f"({width / 72:.3f}x{height / 72:.3f} in)"
        )
        assert abs(width - _TEXTWIDTH_PT) < 0.05, width
    return lines


def main() -> None:
    """Validate numerics, render refined Figure S9, and log the finish audit."""
    import matplotlib

    matplotlib.use("Agg")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    data = load_figure8_data()
    changed = verify_figure_s9_numerics(data)
    logger.info("Table S4 / Section 4.5 numeric audit passed (%d ΔF1 corrections)", len(changed))

    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    figure = FigureS9(data)
    preview = figures / "Figure_S9_preview.png"
    report = figure.save_supplement(figures / "Figure_S9.pdf", preview_png=preview)

    for key in sorted(report):
        value = report[key]
        if isinstance(value, float):
            logger.info("ASSERT %s = %.3f", key, value)
        else:
            logger.info("ASSERT %s = %s", key, value)

    for line in _wcag_boundary_report(figure):
        logger.info("%s", line)
    # Rebuild closed the figure; re-audit PDF bytes only.
    path = figures / "Figure_S9.pdf"
    for line in _pdf_audit(path):
        logger.info("%s", line)
    logger.info("Wrote %s", path)


if __name__ == "__main__":
    main()
