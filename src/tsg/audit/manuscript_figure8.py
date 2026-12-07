"""Manuscript Figure 8 and supplementary Figure S9.

Figure 8 follows Section 4.5. Panel (a) is the RF Macro-F1 phase map,
panel (b) the RF topological, matched Topo-4, and spectral ablation, and panel (c) the
method-resolved disconnection rates of the four thresholded constructions.
Figure S9 holds the LR phase maps and the signed LR minus RF gap. Scores
are read from the cached RQ5 tables. This module does not resynthesize
series or refit classifiers.

Family names come from :mod:`tsg.audit.publication_labels`. Family colors
are the Fig. S7 palette in :data:`tsg.audit.plotting.FAMILY_COLORS`, with
black for the full matrix. Topological and spectral groups are descriptor
subsets, so their hues stay off that palette.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.gridspec import SubplotSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import FAMILY_PUBLICATION_ORDER, family_label

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_RF = "random_forest"
_LR = "logistic"
_MODELS = (_RF, _LR)
_TOPO = "topological_only"
_SPEC = "spectral_only"
_KINDS = (_TOPO, _SPEC)
_PHASE_VIEWS = FAMILY_PUBLICATION_ORDER + ("full",)
_N_DISPLAY = (1500, 1000, 500)
_SNR_DISPLAY = ("inf", "20", "10", "0")
_ENVELOPE = Decimal("0.80")
_TOPO_COLOR = "#1f6a62"
_SPEC_COLOR = "#a34536"
_MATCHED_COLOR = "#5c4d8a"
_F1_VMIN = 0.25
_F1_VMAX = 1.00
_DISC_DARK = "#111111"
# White ink from this rate up. On this red scale the switch sits where
# 0.74 and 0.78 stay light-on-dark; just below it, dark ink contrasts more.
_DISC_WHITE_ABOVE = 0.72
_FRAME = "#cccccc"
_BORDER_INK = "#161616"
_THRESHOLD_METHODS: tuple[tuple[str, str], ...] = (
    ("proximity", "RN"),
    ("proximity", "kNN"),
    ("similarity", "Correlation"),
    ("similarity", "Segment"),
)
_CONNECTED_METHODS: tuple[str, ...] = ("NVG", "HVG", "STN", "OPN")
# Phase row: four families, a wider gap, Full, a hair of air, the colorbar.
# Slots 0, 2, 4, 6 and 8 are the matrices.
_PHASE_WIDTHS = [1, 0.09, 1, 0.09, 1, 0.09, 1, 0.22, 1, 0.04, 0.068]
_PHASE_SLOTS = (0, 2, 4, 6, 8)
_PHASE_WSPACE = 0.0
# Method row: sibling gap, a wider family gap, then a narrow approach to the summary.
# Slots 0, 2, 4, 6 are RN, kNN, Correlation, Segment.
_DISC_WIDTHS = [1, 0.09, 1, 0.16, 1, 0.09, 1, 0.035, 1.08, 0.07]
_DISC_SLOTS = (0, 2, 4, 6)
_SUMMARY_WIDTH = 1.08
# Taller than the heatmaps by about half a line, so the two summary ideas
# can separate without meeting the frame.
_SUMMARY_BOX_ASPECT = 0.77
_NOTE_GRAY = "#5a5a5a"
_METHOD_CELL_RE = re.compile(
    r"(?P<rate>\d+\.\d+)\s*/\s*(?P<s_lcc>\d+\.\d+)\s*\((?P<iqr>\d+\.\d+)\)"
)

# Sequential scales stay off the Fig. S7 family hues. Stops are in data units
# on ``[0.25, 1]`` so the operating-envelope color still sits at Macro-F1 0.80.
def _f1_stop(value: float) -> float:
    """Map a Macro-F1 stop onto the unit interval of the color scale."""
    return (value - _F1_VMIN) / (_F1_VMAX - _F1_VMIN)


_F1_CMAP = LinearSegmentedColormap.from_list(
    "f1_phase",
    [
        (0.00, "#f4f1eb"),
        (_f1_stop(0.60), "#d7e4ef"),
        (_f1_stop(0.70), "#8eb0cb"),
        (_f1_stop(0.80), "#3d6e96"),
        (1.00, "#152c40"),
    ],
)
_DISC_CMAP = LinearSegmentedColormap.from_list(
    "rdisc",
    [
        (0.00, "#f7f4ef"),
        (0.35, "#f4ddd4"),
        (0.60, "#e08b72"),
        (0.85, "#b33b30"),
        (1.00, "#5c1414"),
    ],
)
_F1_NORM = Normalize(vmin=_F1_VMIN, vmax=_F1_VMAX)
_DISC_NORM = Normalize(vmin=0.0, vmax=1.0)


@dataclass(frozen=True)
class Figure8Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` matches the ``cas-sc`` text
        width (192 mm paper, 13.7 mm margins → 164.6 mm), so a font size
        set here is the size printed by ``\\includegraphics[width=\\textwidth]``.
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Raster fallback. Heatmap cells are vector rectangles.
    """

    width_in: float = 6.48
    height_in: float = 6.05
    pad_inches: float = 0.04
    dpi: int = 300


@dataclass(frozen=True)
class PhaseCell:
    """One Macro-F1 on the cached ``N`` × SNR grid."""

    n: int
    snr: str
    view: str
    model: str
    macro_f1: str

    @property
    def value(self) -> float:
        """Macro-F1 as a float for geometry."""
        return float(self.macro_f1)

    @property
    def above_envelope(self) -> bool:
        """True when the Table-S4 three-decimal Macro-F1 meets 0.80.

        The operating border is decided on the same half-up thousandths that
        Table S4 (Panel A) prints, so a cached score such as Visibility
        ``N=1000``, ``SNR=10`` dB under LR (``0.79976...`` → ``0.800``) is
        not dropped by a raw float comparison against ``0.80``.
        """
        rounded = Decimal(self.macro_f1).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        return rounded >= _ENVELOPE


@dataclass(frozen=True)
class DisconnectionCell:
    """Algebraic disconnection rate of one family at one grid cell."""

    n: int
    snr: str
    family: str
    rate: str

    @property
    def value(self) -> float:
        """Disconnection rate as a float."""
        return float(self.rate)


@dataclass(frozen=True)
class SpectralNanCell:
    """Non-finite spectral-descriptor rate at one grid cell."""

    n: int
    snr: str
    rate: str


@dataclass(frozen=True)
class MethodDiscCell:
    """Method-resolved disconnection rate and giant-component size.

    ``rate``, ``s_lcc``, and ``s_iqr`` keep the three-decimal tokens of the
    RQ5 audit table. Figure 8(c) prints ``rate`` at two decimals.
    """

    n: int
    snr: str
    family: str
    method: str
    rate: str
    s_lcc: str
    s_iqr: str

    @property
    def value(self) -> float:
        """Disconnection rate as a float."""
        return float(self.rate)


@dataclass(frozen=True)
class MatchedCardinalityCell:
    """One Topo-4 versus Spectral-4 summary cell from the cardinality control."""

    n: int
    snr: str
    group: str
    model: str
    median: str
    q25: str
    q75: str
    canonical: str
    gap: str = ""

    @property
    def median_value(self) -> float:
        """Median Macro-F1 of the matched topological quartets."""
        return float(self.median)

    @property
    def q25_value(self) -> float:
        """Lower quartile of the matched topological quartets."""
        return float(self.q25)

    @property
    def q75_value(self) -> float:
        """Upper quartile of the matched topological quartets."""
        return float(self.q75)


@dataclass(frozen=True)
class Figure8Data:
    """Cached RQ5 tables behind Figure 8 and Figure S9."""

    phase: tuple[PhaseCell, ...]
    disconnection: tuple[DisconnectionCell, ...]
    spectral_nan: tuple[SpectralNanCell, ...]
    methods: tuple[MethodDiscCell, ...]
    matched: tuple[MatchedCardinalityCell, ...] = ()

    def phase_cell(self, n: int, snr: str, view: str, model: str) -> PhaseCell:
        """Return the unique Macro-F1 row for one grid cell and view."""
        matches = [
            row
            for row in self.phase
            if row.n == n and row.snr == snr and row.view == view and row.model == model
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one phase row for N={n} SNR={snr} {view}/{model}")
        return matches[0]

    def disconnection_cell(self, n: int, snr: str, family: str) -> DisconnectionCell:
        """Return the unique disconnection row for one family and cell."""
        matches = [
            row
            for row in self.disconnection
            if row.n == n and row.snr == snr and row.family == family
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one disconnection row for N={n} SNR={snr} {family}")
        return matches[0]

    def spectral_nan_cell(self, n: int, snr: str) -> SpectralNanCell:
        """Return the unique non-finite spectral rate for one cell."""
        matches = [row for row in self.spectral_nan if row.n == n and row.snr == snr]
        if len(matches) != 1:
            raise KeyError(f"expected one spectral-NaN row for N={n} SNR={snr}")
        return matches[0]

    def method_cell(self, n: int, snr: str, method: str) -> MethodDiscCell:
        """Return the unique method-resolved disconnection row."""
        matches = [
            row
            for row in self.methods
            if row.n == n and row.snr == snr and row.method == method
        ]
        if len(matches) != 1:
            raise KeyError(f"expected one method row for N={n} SNR={snr} {method}")
        return matches[0]

    def matched_cell(
        self,
        n: int,
        snr: str,
        group: str,
        model: str,
    ) -> MatchedCardinalityCell | None:
        """Return the matched-cardinality row, or ``None`` when that control is absent."""
        matches = [
            row
            for row in self.matched
            if row.n == n and row.snr == snr and row.group == group and row.model == model
        ]
        if len(matches) > 1:
            raise KeyError(f"duplicate matched-cardinality row N={n} SNR={snr} {group}/{model}")
        return matches[0] if matches else None


def default_tables_dir() -> Path:
    """Return the N=1500 / SNR=20 dB paper-bundle table directory."""
    return (
        Path(__file__).resolve().parents[3]
        / "outputs"
        / "n1500_snr20_bundle"
        / "paper_bundle"
        / "tables"
    )


def default_method_table() -> Path:
    """Return the RQ5 method-resolved disconnection table."""
    return (
        Path(__file__).resolve().parents[3]
        / "paper"
        / "mejoras"
        / "table_s2_method_resolved.md"
    )


def format_macro_f1(token: str) -> str:
    """Round a cached Macro-F1 half away from zero to three decimals."""
    value = Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{value:.3f}"


def format_macro_f1_cell(token: str) -> str:
    """Round a cached Macro-F1 half away from zero to two decimals.

    Figure 8(a) prints this shorter form. Table S4 keeps
    :func:`format_macro_f1`.
    """
    value = Decimal(token).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{value:.2f}"


def format_gap(topo_token: str, spec_token: str) -> str:
    """Return the topological minus spectral gap of the printed scores.

    Section 4.5 quotes the difference of the three-decimal Macro-F1 values
    (``+0.038`` on clean series and ``+0.173`` at ``0 dB``, both at
    ``N=1500`` under RF). Rounding the raw difference instead would print
    ``+0.174`` at ``0 dB``. Table S7, Panel B, uses this difference.
    """
    gap = Decimal(format_macro_f1(topo_token)) - Decimal(format_macro_f1(spec_token))
    return f"+{gap:.3f}"


def format_stored_gap(token: str) -> str:
    """Round a raw Topo-4 minus Spectral-4 gap half-up to three decimals.

    Table S8, Panel A, prints this rounding of ``gap_median``. Subtracting
    the already-rounded scores would print ``+0.112`` at ``N=1500``,
    ``0 dB`` instead of the published ``+0.113``.
    """
    value = Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if value == 0:
        return "+0.000"
    sign = "+" if value > 0 else "-"
    return sign + f"{abs(value):.3f}"


def format_disc(token: str) -> str:
    """Round a disconnection rate half away from zero to three decimals."""
    value = Decimal(token).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{value:.3f}"


def format_rate_cell(token: str) -> str:
    """Round a method-resolved rate half away from zero to two decimals.

    Figure 8(c) prints this shorter form. Table S4, Panel C keeps three
    decimals.
    """
    value = Decimal(token).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{value:.2f}"


def format_compact_signed(delta: Decimal) -> str:
    """Signed two-decimal gap without a leading zero.

    Figure S9(b) prints ``-.20``, ``+.02``, and ``.00`` so a 7 pt numeral
    fits a four-column cell. Values that round to zero are normalized to
    ``.00`` (never ``-0.00``).
    """
    quantized = delta.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantized == 0:
        return ".00"
    sign = "+" if quantized > 0 else "-"
    return sign + f"{abs(quantized):.2f}"[1:]


def format_signed_delta(lr_token: str, rf_token: str) -> str:
    """Return LR minus RF from the unrounded cached scores, for display.

    Figure S9(b) subtracts the exact Macro-F1 tokens behind Table S4
    (Panel A) and rounds once to two decimals for the cell label. That
    avoids the double-rounding artifact of subtracting the two-decimal
    phase-map printouts.
    """
    delta = Decimal(lr_token) - Decimal(rf_token)
    return format_compact_signed(delta)


def exact_signed_delta(lr_token: str, rf_token: str) -> Decimal:
    """Return the unrounded ``F1_LR - F1_RF`` used by Figure S9(b) colors."""
    return Decimal(lr_token) - Decimal(rf_token)


def _double_rounded_signed_delta(lr_token: str, rf_token: str) -> str:
    """Legacy two-decimal-minus-two-decimal gap (for change audits only)."""
    delta = Decimal(format_macro_f1_cell(lr_token)) - Decimal(format_macro_f1_cell(rf_token))
    return format_compact_signed(delta)


# Table S4 (Panel A) three-decimal Macro-F1 scores: (N, SNR, model, view).
_TABLE_S4_PANEL_A: dict[tuple[int, str, str, str], str] = {
    (500, "inf", _RF, "visibility"): "0.907",
    (500, "inf", _RF, "proximity"): "0.870",
    (500, "inf", _RF, "transition"): "0.909",
    (500, "inf", _RF, "similarity"): "0.695",
    (500, "inf", _RF, "full"): "0.965",
    (500, "inf", _LR, "visibility"): "0.882",
    (500, "inf", _LR, "proximity"): "0.858",
    (500, "inf", _LR, "transition"): "0.712",
    (500, "inf", _LR, "similarity"): "0.660",
    (500, "inf", _LR, "full"): "0.961",
    (500, "20", _RF, "visibility"): "0.837",
    (500, "20", _RF, "proximity"): "0.769",
    (500, "20", _RF, "transition"): "0.714",
    (500, "20", _RF, "similarity"): "0.665",
    (500, "20", _RF, "full"): "0.875",
    (500, "20", _LR, "visibility"): "0.814",
    (500, "20", _LR, "proximity"): "0.756",
    (500, "20", _LR, "transition"): "0.654",
    (500, "20", _LR, "similarity"): "0.670",
    (500, "20", _LR, "full"): "0.833",
    (500, "10", _RF, "visibility"): "0.748",
    (500, "10", _RF, "proximity"): "0.536",
    (500, "10", _RF, "transition"): "0.563",
    (500, "10", _RF, "similarity"): "0.733",
    (500, "10", _RF, "full"): "0.839",
    (500, "10", _LR, "visibility"): "0.749",
    (500, "10", _LR, "proximity"): "0.538",
    (500, "10", _LR, "transition"): "0.556",
    (500, "10", _LR, "similarity"): "0.648",
    (500, "10", _LR, "full"): "0.697",
    (500, "0", _RF, "visibility"): "0.384",
    (500, "0", _RF, "proximity"): "0.319",
    (500, "0", _RF, "transition"): "0.298",
    (500, "0", _RF, "similarity"): "0.247",
    (500, "0", _RF, "full"): "0.495",
    (500, "0", _LR, "visibility"): "0.405",
    (500, "0", _LR, "proximity"): "0.360",
    (500, "0", _LR, "transition"): "0.325",
    (500, "0", _LR, "similarity"): "0.271",
    (500, "0", _LR, "full"): "0.506",
    (1000, "inf", _RF, "visibility"): "0.945",
    (1000, "inf", _RF, "proximity"): "0.962",
    (1000, "inf", _RF, "transition"): "0.942",
    (1000, "inf", _RF, "similarity"): "0.838",
    (1000, "inf", _RF, "full"): "1.000",
    (1000, "inf", _LR, "visibility"): "0.943",
    (1000, "inf", _LR, "proximity"): "0.930",
    (1000, "inf", _LR, "transition"): "0.830",
    (1000, "inf", _LR, "similarity"): "0.868",
    (1000, "inf", _LR, "full"): "0.974",
    (1000, "20", _RF, "visibility"): "0.922",
    (1000, "20", _RF, "proximity"): "0.829",
    (1000, "20", _RF, "transition"): "0.741",
    (1000, "20", _RF, "similarity"): "0.858",
    (1000, "20", _RF, "full"): "0.975",
    (1000, "20", _LR, "visibility"): "0.874",
    (1000, "20", _LR, "proximity"): "0.803",
    (1000, "20", _LR, "transition"): "0.672",
    (1000, "20", _LR, "similarity"): "0.866",
    (1000, "20", _LR, "full"): "0.875",
    (1000, "10", _RF, "visibility"): "0.822",
    (1000, "10", _RF, "proximity"): "0.671",
    (1000, "10", _RF, "transition"): "0.610",
    (1000, "10", _RF, "similarity"): "0.850",
    (1000, "10", _RF, "full"): "0.913",
    (1000, "10", _LR, "visibility"): "0.800",
    (1000, "10", _LR, "proximity"): "0.623",
    (1000, "10", _LR, "transition"): "0.580",
    (1000, "10", _LR, "similarity"): "0.831",
    (1000, "10", _LR, "full"): "0.855",
    (1000, "0", _RF, "visibility"): "0.513",
    (1000, "0", _RF, "proximity"): "0.364",
    (1000, "0", _RF, "transition"): "0.302",
    (1000, "0", _RF, "similarity"): "0.417",
    (1000, "0", _RF, "full"): "0.604",
    (1000, "0", _LR, "visibility"): "0.532",
    (1000, "0", _LR, "proximity"): "0.399",
    (1000, "0", _LR, "transition"): "0.359",
    (1000, "0", _LR, "similarity"): "0.374",
    (1000, "0", _LR, "full"): "0.624",
    (1500, "inf", _RF, "visibility"): "0.969",
    (1500, "inf", _RF, "proximity"): "0.975",
    (1500, "inf", _RF, "transition"): "0.949",
    (1500, "inf", _RF, "similarity"): "0.893",
    (1500, "inf", _RF, "full"): "0.994",
    (1500, "inf", _LR, "visibility"): "0.949",
    (1500, "inf", _LR, "proximity"): "0.950",
    (1500, "inf", _LR, "transition"): "0.809",
    (1500, "inf", _LR, "similarity"): "0.872",
    (1500, "inf", _LR, "full"): "0.994",
    (1500, "20", _RF, "visibility"): "0.923",
    (1500, "20", _RF, "proximity"): "0.884",
    (1500, "20", _RF, "transition"): "0.795",
    (1500, "20", _RF, "similarity"): "0.884",
    (1500, "20", _RF, "full"): "0.955",
    (1500, "20", _LR, "visibility"): "0.894",
    (1500, "20", _LR, "proximity"): "0.826",
    (1500, "20", _LR, "transition"): "0.696",
    (1500, "20", _LR, "similarity"): "0.814",
    (1500, "20", _LR, "full"): "0.909",
    (1500, "10", _RF, "visibility"): "0.859",
    (1500, "10", _RF, "proximity"): "0.581",
    (1500, "10", _RF, "transition"): "0.566",
    (1500, "10", _RF, "similarity"): "0.900",
    (1500, "10", _RF, "full"): "0.909",
    (1500, "10", _LR, "visibility"): "0.850",
    (1500, "10", _LR, "proximity"): "0.634",
    (1500, "10", _LR, "transition"): "0.512",
    (1500, "10", _LR, "similarity"): "0.830",
    (1500, "10", _LR, "full"): "0.837",
    (1500, "0", _RF, "visibility"): "0.609",
    (1500, "0", _RF, "proximity"): "0.399",
    (1500, "0", _RF, "transition"): "0.342",
    (1500, "0", _RF, "similarity"): "0.485",
    (1500, "0", _RF, "full"): "0.699",
    (1500, "0", _LR, "visibility"): "0.555",
    (1500, "0", _LR, "proximity"): "0.404",
    (1500, "0", _LR, "transition"): "0.358",
    (1500, "0", _LR, "similarity"): "0.507",
    (1500, "0", _LR, "full"): "0.605",
}

# Section 4.5 Full-matrix exact gaps and the two-decimal Figure S9(b) labels.
_SECTION_45_FULL_GAPS: tuple[tuple[int, str, str, str], ...] = (
    (1500, "20", "-0.046", "-.05"),
    (1500, "10", "-0.072", "-.07"),
    (1500, "0", "-0.094", "-.09"),
    (1000, "20", "-0.100", "-.10"),
    (1000, "0", "+0.020", "+.02"),
    (500, "20", "-0.042", "-.04"),
    (500, "10", "-0.142", "-.14"),
    (500, "0", "+0.011", "+.01"),
)


def verify_figure_s9_numerics(data: Figure8Data | None = None) -> list[str]:
    """Assert Figure S9 numerics against Table S4 / Section 4.5.

    Parameters
    ----------
    data
        Cached RQ5 tables. Loaded from the paper bundle when omitted.

    Returns
    -------
    list of str
        Human-readable lines listing every cell whose two-decimal
        ``ΔF1`` label changes after removing double rounding.
    """
    cache = data if data is not None else load_figure8_data()
    for (n, snr, model, view), expected in _TABLE_S4_PANEL_A.items():
        cell = cache.phase_cell(n, snr, view, model)
        assert format_macro_f1(cell.macro_f1) == expected, (
            f"Table S4 Panel A mismatch: N={n} SNR={snr} {model}/{view}: "
            f"{format_macro_f1(cell.macro_f1)} != {expected}"
        )

    visibility = cache.phase_cell(1000, "10", "visibility", _LR)
    proximity = cache.phase_cell(1000, "20", "proximity", _LR)
    assert format_macro_f1(visibility.macro_f1) == "0.800"
    assert visibility.above_envelope is True
    assert format_macro_f1(proximity.macro_f1) == "0.803"
    assert proximity.above_envelope is True

    for n, snr, quoted, label in _SECTION_45_FULL_GAPS:
        lr = cache.phase_cell(n, snr, "full", _LR)
        rf = cache.phase_cell(n, snr, "full", _RF)
        exact = exact_signed_delta(lr.macro_f1, rf.macro_f1)
        rounded3 = exact.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        signed = f"{rounded3:+.3f}"
        assert signed == quoted, f"Full N={n} SNR={snr}: {signed} != {quoted}"
        assert format_compact_signed(exact) == label, (
            f"Full N={n} SNR={snr}: label {format_compact_signed(exact)} != {label}"
        )

    changed: list[str] = []
    for view in _PHASE_VIEWS:
        for n in _N_DISPLAY:
            for snr in _SNR_DISPLAY:
                lr = cache.phase_cell(n, snr, view, _LR)
                rf = cache.phase_cell(n, snr, view, _RF)
                legacy = _double_rounded_signed_delta(lr.macro_f1, rf.macro_f1)
                corrected = format_signed_delta(lr.macro_f1, rf.macro_f1)
                if legacy != corrected:
                    changed.append(
                        f"{view_name(view)} N={n} SNR={snr}: "
                        f"{legacy} -> {corrected} "
                        f"(exact={float(exact_signed_delta(lr.macro_f1, rf.macro_f1)):+.6f})"
                    )
    assert changed, "expected at least one double-rounding correction"
    return changed


def format_slcc_note(tokens: tuple[str, ...] | list[str]) -> str:
    """Median giant-component note at 0 dB, printed to two decimals.

    A constant median is printed as ``=``. A median that stays at or above
    0.90 across the three lengths is printed as a lower bound. Any wider
    drop is printed as the observed min--max range. Three-decimal medians
    stay in Table S4, Panel C. The figure caption states that the note is
    the 0 dB median.
    """
    if not tokens:
        raise ValueError("s_LCC note requires at least one cell")
    values = [Decimal(token) for token in tokens]
    low, high = min(values), max(values)
    low2 = low.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    high2 = high.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if high - low <= Decimal("0.0005"):
        return rf"$s_{{\mathrm{{LCC}}}} = {low2:.2f}$"
    if low >= Decimal("0.90"):
        return rf"$s_{{\mathrm{{LCC}}}} \geq {low2:.2f}$"
    return rf"$s_{{\mathrm{{LCC}}}}$: {low2:.2f}–{high2:.2f}"


def format_nan(token: str) -> str:
    """Round a non-finite spectral rate half away from zero to four decimals."""
    value = Decimal(token).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return f"{value:.4f}"


def snr_label(snr: str) -> str:
    """Axis label for one cached SNR token."""
    if snr == "inf":
        return r"$\infty$"
    return str(snr)


def view_name(view: str) -> str:
    """Table 2 family name, or ``Full`` for the joint matrix."""
    if view == "full":
        return "Full"
    return family_label(view)


def view_color(view: str) -> str:
    """Fig. S7 family color, or black for the full matrix."""
    if view == "full":
        return _FULL
    return FAMILY_COLORS[view]


def model_name(model: str) -> str:
    """Short classifier name used in the manuscript."""
    names = {_RF: "RF", _LR: "LR"}
    if model not in names:
        raise KeyError(f"unknown classifier {model}")
    return names[model]


def kind_name(kind: str) -> str:
    """Publication name of a descriptor-group ablation."""
    names = {_TOPO: "Topological (10)", _SPEC: "Spectral (4)"}
    if kind not in names:
        raise KeyError(f"unknown descriptor group {kind}")
    return names[kind]


def kind_color(kind: str) -> str:
    """Hue for a descriptor group, distinct from the family palette."""
    colors = {_TOPO: _TOPO_COLOR, _SPEC: _SPEC_COLOR}
    if kind not in colors:
        raise KeyError(f"unknown descriptor group {kind}")
    return colors[kind]


def envelope_segments(mask: np.ndarray) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Outer boundary of the ``Macro-F1 ≥ 0.80`` cells.

    Parameters
    ----------
    mask
        Boolean array in display order, row 0 at the top of the heatmap.

    Returns
    -------
    list
        Line segments in heatmap data coordinates. Shared edges of two
        qualifying cells are omitted, so the path is the region outline.
    """
    rows, cols = mask.shape
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for i in range(rows):
        for j in range(cols):
            if not bool(mask[i, j]):
                continue
            x0, x1 = j - 0.5, j + 0.5
            y0, y1 = i - 0.5, i + 0.5
            if i == 0 or not bool(mask[i - 1, j]):
                segments.append(((x0, y0), (x1, y0)))
            if i == rows - 1 or not bool(mask[i + 1, j]):
                segments.append(((x0, y1), (x1, y1)))
            if j == 0 or not bool(mask[i, j - 1]):
                segments.append(((x0, y0), (x0, y1)))
            if j == cols - 1 or not bool(mask[i, j + 1]):
                segments.append(((x1, y0), (x1, y1)))
    return segments


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source.name} is missing columns {missing}")


def _normalize_snr(token: str) -> str:
    text = str(token).strip()
    if text.lower() in {"inf", "infinity", "+inf"}:
        return "inf"
    return str(int(Decimal(text)))


def _relative_luminance(rgb: tuple[float, ...]) -> float:
    """WCAG relative luminance of an sRGB triple in 0–1."""

    def _linear(channel: float) -> float:
        value = float(channel)
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = (_linear(channel) for channel in rgb[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _text_color(rgba: tuple[float, ...]) -> str:
    """Choose ``#222222`` or ``#ffffff`` by WCAG contrast against ``rgba``."""
    luminance = _relative_luminance(rgba[:3])
    contrast_dark = (luminance + 0.05) / 0.05
    contrast_light = 1.05 / (luminance + 0.05)
    return "#ffffff" if contrast_light > contrast_dark else _INK


def load_method_cells(path: Path | None = None) -> tuple[MethodDiscCell, ...]:
    """Parse the RQ5 method-resolved disconnection table.

    Parameters
    ----------
    path
        Markdown table written by ``scripts/audit_rq5_method_disconnection.py``.
        Defaults to ``paper/mejoras/table_s2_method_resolved.md``.

    Returns
    -------
    tuple of MethodDiscCell
        Twelve cells for each of RN, kNN, Correlation, and Segment.

    Raises
    ------
    ValueError
        If a cell is missing, duplicated, or the connectivity-guaranteed
        methods are not exactly zero in the audit note.
    """
    source = default_method_table() if path is None else Path(path)
    text = source.read_text(encoding="utf-8")
    if "observed max `r_disc = 0.0000`" not in text:
        raise ValueError(f"{source.name} does not record r_disc = 0.0000 for NVG/HVG/STN/OPN")
    family_of = {method: family for family, method in _THRESHOLD_METHODS}
    rows: list[MethodDiscCell] = []
    for line in text.splitlines():
        if not line.startswith("|") or "---" in line or "SNR" in line:
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) != 6:
            continue
        n = int(parts[0])
        snr = _normalize_snr(parts[1])
        for method, raw in zip(("RN", "kNN", "Correlation", "Segment"), parts[2:], strict=True):
            match = _METHOD_CELL_RE.search(raw)
            if match is None:
                raise ValueError(f"unparsed method cell {raw!r} in {source.name}")
            rows.append(
                MethodDiscCell(
                    n=n,
                    snr=snr,
                    family=family_of[method],
                    method=method,
                    rate=match.group("rate"),
                    s_lcc=match.group("s_lcc"),
                    s_iqr=match.group("iqr"),
                )
            )
    seen: set[tuple[int, str, str]] = set()
    for row in rows:
        key = (row.n, row.snr, row.method)
        if key in seen:
            raise ValueError(f"duplicate method cell {key} in {source.name}")
        seen.add(key)
    for n in _N_DISPLAY:
        for snr in _SNR_DISPLAY:
            for _family, method in _THRESHOLD_METHODS:
                if (n, snr, method) not in seen:
                    raise ValueError(f"{source.name} is missing N={n} SNR={snr} {method}")
    logger.info("Loaded %d method-resolved disconnection cells from %s", len(rows), source.name)
    return tuple(rows)


def load_matched_cardinality(path: Path | str) -> tuple[MatchedCardinalityCell, ...]:
    """Load Topo-4 median, quartiles and the canonical quartet from Control 2.

    Parameters
    ----------
    path
        ``control2_summary.csv``. SNR keys use the same ``inf`` token as the
        phase-map tables. Values stay as written so the figure does not
        re-round them.

    Returns
    -------
    tuple of MatchedCardinalityCell
        One row per ``(N, SNR, group, model)``.
    """
    source = Path(path)
    frame = pd.read_csv(source, dtype=str)
    required = (
        "N",
        "SNR",
        "group",
        "model",
        "topo4_median",
        "topo4_q25",
        "topo4_q75",
        "canonical_macro_f1",
    )
    _require_columns(frame, required, source)
    has_gap = "gap_median" in frame.columns
    rows: list[MatchedCardinalityCell] = []
    seen: set[tuple[int, str, str, str]] = set()
    for record in frame.to_dict(orient="records"):
        cell = MatchedCardinalityCell(
            n=int(record["N"]),
            snr=_normalize_snr(str(record["SNR"])),
            group=str(record["group"]),
            model=str(record["model"]),
            median=str(record["topo4_median"]),
            q25=str(record["topo4_q25"]),
            q75=str(record["topo4_q75"]),
            canonical=str(record["canonical_macro_f1"]),
            gap=str(record["gap_median"]) if has_gap else "",
        )
        key = (cell.n, cell.snr, cell.group, cell.model)
        if key in seen:
            raise ValueError(f"duplicate matched-cardinality cell {key} in {source.name}")
        seen.add(key)
        rows.append(cell)
    logger.info("Loaded %d matched-cardinality cells from %s", len(rows), source.name)
    return tuple(rows)


def load_figure8_data(
    tables_dir: Path | None = None,
    method_table: Path | None = None,
    matched_csv: Path | str | None = None,
) -> Figure8Data:
    """Load the cached RQ5 tables used by Figure 8 and Figure S9.

    Parameters
    ----------
    tables_dir
        Directory that holds the ``b5_phase_*.csv`` exports. Defaults to the
        N=1500 / SNR=20 dB paper bundle.
    method_table
        Markdown table of method-resolved ``r_disc`` and ``s_LCC``. Defaults
        to the RQ5 audit export.

    Returns
    -------
    Figure8Data
        Phase-map scores, family disconnection rates, spectral NaN rates, and
        method-resolved disconnection cells.

    Raises
    ------
    ValueError
        If a required column is absent, a cell is duplicated, Visibility or
        Transition is disconnected, or any spectral descriptor is non-finite.
    """
    directory = default_tables_dir() if tables_dir is None else Path(tables_dir)
    phase_path = directory / "b5_phase_phase_map_f1.csv"
    disc_path = directory / "b5_phase_disconnection_by_family.csv"
    nan_path = directory / "b5_phase_nan_rates.csv"
    phase = pd.read_csv(phase_path, dtype=str)
    disc = pd.read_csv(disc_path, dtype=str)
    nan_rates = pd.read_csv(nan_path, dtype=str)
    _require_columns(
        phase,
        ("N", "SNR", "view", "model", "macro_f1_mean"),
        phase_path,
    )
    _require_columns(
        disc,
        ("N", "SNR", "visibility_disc_rate", "transition_disc_rate", "proximity_disc_rate", "similarity_disc_rate"),
        disc_path,
    )
    _require_columns(nan_rates, ("N", "SNR", "spectral_nan_rate"), nan_path)

    phase_rows = [
        PhaseCell(
            n=int(record["N"]),
            snr=_normalize_snr(str(record["SNR"])),
            view=str(record["view"]),
            model=str(record["model"]),
            macro_f1=str(record["macro_f1_mean"]),
        )
        for record in phase.to_dict(orient="records")
    ]
    disc_rows: list[DisconnectionCell] = []
    for record in disc.to_dict(orient="records"):
        n = int(record["N"])
        snr = _normalize_snr(str(record["SNR"]))
        for family in FAMILY_PUBLICATION_ORDER:
            disc_rows.append(
                DisconnectionCell(
                    n=n,
                    snr=snr,
                    family=family,
                    rate=str(record[f"{family}_disc_rate"]),
                )
            )
    nan_rows = [
        SpectralNanCell(
            n=int(record["N"]),
            snr=_normalize_snr(str(record["SNR"])),
            rate=str(record["spectral_nan_rate"]),
        )
        for record in nan_rates.to_dict(orient="records")
    ]
    matched = () if matched_csv is None else load_matched_cardinality(matched_csv)
    data = Figure8Data(
        phase=tuple(phase_rows),
        disconnection=tuple(disc_rows),
        spectral_nan=tuple(nan_rows),
        methods=load_method_cells(method_table),
        matched=matched,
    )
    views = _PHASE_VIEWS + _KINDS
    for n in _N_DISPLAY:
        for snr in _SNR_DISPLAY:
            for view in views:
                for model in _MODELS:
                    data.phase_cell(n, snr, view, model)
            for family in FAMILY_PUBLICATION_ORDER:
                cell = data.disconnection_cell(n, snr, family)
                if family in {"visibility", "transition"} and Decimal(cell.rate) != 0:
                    raise ValueError(f"{family} is disconnected at N={n} SNR={snr}: {cell.rate}")
            nan_cell = data.spectral_nan_cell(n, snr)
            if Decimal(nan_cell.rate) != 0:
                raise ValueError(f"spectral NaN rate is nonzero at N={n} SNR={snr}")
        logger.info(
        "Loaded Figure 8 cache: %d phase rows, %d disconnection rows, %d NaN rows, %d method rows, %d matched rows",
        len(data.phase),
        len(data.disconnection),
        len(data.spectral_nan),
        len(data.methods),
        len(data.matched),
    )
    return data


class PhaseMapFigure:
    """Three-panel Figure 8 for the RQ5 length-versus-noise audit."""

    def __init__(self, data: Figure8Data | None = None, style: Figure8Style | None = None) -> None:
        self.data = data if data is not None else load_figure8_data()
        self.style = style or Figure8Style()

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
            3,
            1,
            height_ratios=[0.92, 1.12, 1.22],
            hspace=0.56,
            left=0.064,
            right=0.985,
            top=0.955,
            bottom=0.055,
        )
        self._draw_phase_maps(fig, outer[0])
        self._draw_ablation(fig, outer[1])
        self._draw_disconnection(fig, outer[2])
        logger.info("Built Figure 8 at %.2f x %.2f in", style.width_in, style.height_in)
        return fig

    def save(self, path: Path) -> Path:
        """Write the vector PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_8.pdf``.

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

    def build_supplement(self) -> plt.Figure:
        """Return Figure S9: LR phase maps over the signed LR minus RF gap.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        self._apply_style()
        style = self.style
        # Compact two-panel canvas. box_aspect centers each heatmap in its
        # gridspec cell; pin (a) to the cell floor and (b) to the cell ceiling
        # so the dead band between rows collapses to the shared hspace.
        height_in = 3.28
        fig = plt.figure(figsize=(style.width_in, height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        outer = fig.add_gridspec(
            2,
            1,
            height_ratios=[1.08, 1.0],
            hspace=0.18,
            left=0.064,
            right=0.985,
            top=0.88,
            bottom=0.11,
        )
        self._draw_f1_row(
            fig,
            outer[0],
            _LR,
            letter="(a)",
            gid_prefix="supp-phase",
            border_note=True,
            show_x=False,
            xlabel=False,
        )
        self._draw_delta_row(fig, outer[1])
        self._anchor_supplement_rows(fig)
        logger.info("Built Figure S9 at %.2f x %.2f in", style.width_in, height_in)
        return fig

    def _anchor_supplement_rows(self, fig: plt.Figure) -> None:
        """Pin Figure S9 heatmaps to close the vertical dead band."""
        for ax in fig.axes:
            gid = ax.get_gid() or ""
            if "gap" in gid:
                continue
            if gid.startswith("supp-phase-"):
                ax.set_anchor("S")
            elif gid.startswith("supp-delta-"):
                ax.set_anchor("N")

    def save_supplement(self, path: Path) -> Path:
        """Write Figure S9 as a vector PDF and close it.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S9.pdf``.

        Returns
        -------
        pathlib.Path
            ``path`` after a successful write.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure = self.build_supplement()
        # Slightly larger outer pad than Figure 8 so (a) titles and the border
        # key stay inside the tight bbox (CSF / FIGURE_STYLE.md).
        pad_inches = max(self.style.pad_inches, 0.06)
        try:
            figure.savefig(
                path,
                format="pdf",
                bbox_inches="tight",
                pad_inches=pad_inches,
                facecolor="white",
                dpi=self.style.dpi,
            )
        finally:
            plt.close(figure)
        logger.info("Wrote %s", path)
        return path

    def _blank_phase_gaps(self, fig: plt.Figure, grid: SubplotSpec, gid_prefix: str) -> None:
        """Hide the spacer columns that separate phase matrices."""
        occupied = set(_PHASE_SLOTS) | {len(_PHASE_WIDTHS) - 1}
        for slot in range(len(_PHASE_WIDTHS)):
            if slot in occupied:
                continue
            gap = fig.add_subplot(grid[0, slot])
            gap.set_axis_off()
            gap.set_gid(f"{gid_prefix}-gap-{slot}")

    def _draw_delta_row(self, fig: plt.Figure, spec: SubplotSpec) -> None:
        """Signed two-decimal ``LR - RF`` maps on a zero-centered scale."""
        matrices = [self._delta_matrix(view) for view in _PHASE_VIEWS]
        flat = np.concatenate([values.ravel() for values, _texts in matrices])
        vmin = float(np.min(flat))
        vmax = float(np.max(flat))
        if vmin >= 0.0 or vmax <= 0.0:
            raise ValueError(f"LR-RF gap does not cross zero (min={vmin}, max={vmax})")
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        cmap = plt.get_cmap("RdBu")
        grid = spec.subgridspec(1, len(_PHASE_WIDTHS), width_ratios=_PHASE_WIDTHS, wspace=_PHASE_WSPACE)
        axes: list[plt.Axes] = []
        for col, (view, (values, texts)) in enumerate(zip(_PHASE_VIEWS, matrices, strict=True)):
            ax = fig.add_subplot(grid[0, _PHASE_SLOTS[col]])
            ax.set_gid(f"supp-delta-{view}")
            self._paint_heatmap(
                ax,
                values,
                texts,
                mask=None,
                cmap=cmap,
                norm=norm,
                outline=False,
                fontsize=7.0,
            )
            self._decorate_heatmap(ax, show_y=col == 0, show_x=True)
            axes.append(ax)
        self._blank_phase_gaps(fig, grid, "supp-delta")
        self._span_xlabel(axes[0], axes[4], r"SNR (dB)")
        self._panel_letter(axes[0], "(b)", x=-0.34, y=1.06)
        cax = fig.add_subplot(grid[0, len(_PHASE_WIDTHS) - 1])
        cax.set_gid("supp-delta-colorbar")
        cax.set_box_aspect((3.0 / 4.0) / _PHASE_WIDTHS[-1])
        self._paint_colorbar(
            cax,
            cmap,
            norm,
            (vmin, 0.0, vmax),
            (
                format_compact_signed(Decimal(str(round(vmin, 2)))),
                "0",
                format_compact_signed(Decimal(str(round(vmax, 2)))),
            ),
            r"$\Delta$F1",
        )

    def _draw_phase_maps(self, fig: plt.Figure, spec: SubplotSpec) -> None:
        self._draw_f1_row(
            fig,
            spec,
            _RF,
            letter="(a)",
            gid_prefix="phase",
            border_note=True,
        )

    def _draw_f1_row(
        self,
        fig: plt.Figure,
        spec: SubplotSpec,
        model: str,
        *,
        letter: str | None,
        gid_prefix: str,
        border_note: bool,
        show_x: bool = True,
        xlabel: bool = True,
    ) -> list[plt.Axes]:
        """One row of five Macro-F1 matrices plus the shared color scale."""
        grid = spec.subgridspec(1, len(_PHASE_WIDTHS), width_ratios=_PHASE_WIDTHS, wspace=_PHASE_WSPACE)
        axes: list[plt.Axes] = []
        for col, view in enumerate(_PHASE_VIEWS):
            ax = fig.add_subplot(grid[0, _PHASE_SLOTS[col]])
            ax.set_gid(f"{gid_prefix}-{model}-{view}")
            values, texts, mask = self._phase_matrix(view, model)
            self._paint_heatmap(
                ax,
                values,
                texts,
                mask,
                _F1_CMAP,
                _F1_NORM,
                outline=True,
                fontsize=7.6,
            )
            self._decorate_heatmap(ax, show_y=col == 0, show_x=show_x)
            ax.set_title(
                view_name(view),
                fontsize=8.0,
                color=view_color(view),
                pad=3.0,
            )
            axes.append(ax)
        self._blank_phase_gaps(fig, grid, gid_prefix)
        if xlabel:
            self._span_xlabel(axes[0], axes[4], r"SNR (dB)")
        if letter is not None:
            self._panel_letter(axes[0], letter, x=-0.34, y=1.22)
        cax = fig.add_subplot(grid[0, len(_PHASE_WIDTHS) - 1])
        cax.set_gid(f"{gid_prefix}-colorbar")
        cax.set_box_aspect((3.0 / 4.0) / _PHASE_WIDTHS[-1])
        self._paint_colorbar(
            cax,
            _F1_CMAP,
            _F1_NORM,
            (_F1_VMIN, 0.50, 0.80, _F1_VMAX),
            ("0.25", "0.50", "0.80", "1"),
            "Macro-F1",
        )
        if border_note:
            self._paint_border_key(axes[-1])
        return axes

    def _draw_ablation(self, fig: plt.Figure, spec: SubplotSpec) -> None:
        grid = spec.subgridspec(1, 3, wspace=0.16)
        axes: list[plt.Axes] = []
        for index, n in enumerate((500, 1000, 1500)):
            ax = fig.add_subplot(grid[0, index], sharey=axes[0] if axes else None)
            ax.set_gid(f"ablation-{n}")
            self._paint_ablation(ax, n)
            axes.append(ax)
        self._panel_letter(axes[0], "(b)")
        handles = []
        for kind in _KINDS:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=kind_color(kind),
                    marker="o",
                    markersize=4.2,
                    markerfacecolor=kind_color(kind),
                    markeredgecolor=kind_color(kind),
                    markeredgewidth=0.8,
                    linestyle="-",
                    linewidth=1.15,
                    label=f"{kind_name(kind)}, RF",
                )
            )
        if any(self._matched_curve(n, _RF) is not None for n in (500, 1000, 1500)):
            handles.append(
                (
                    Patch(
                        facecolor=_MATCHED_COLOR,
                        edgecolor="none",
                        alpha=0.18,
                    ),
                    Line2D(
                        [0],
                        [0],
                        color=_MATCHED_COLOR,
                        marker="D",
                        markersize=3.8,
                        markerfacecolor=_MATCHED_COLOR,
                        markeredgecolor=_MATCHED_COLOR,
                        linestyle="-",
                        linewidth=1.15,
                    ),
                )
            )
        labels = [handle.get_label() for handle in handles[:-1]] if handles and isinstance(handles[-1], tuple) else None
        legend_kwargs = {
            "frameon": False,
            "fontsize": 7.2,
            "loc": "lower center",
            "bbox_to_anchor": (0.5, 1.16),
            "ncol": 3,
            "borderaxespad": 0.0,
            "handlelength": 2.1,
            "handletextpad": 0.35,
            "columnspacing": 0.9,
            "labelspacing": 0.25,
        }
        if labels is not None:
            labels.append("Topo-4 median (IQR), RF")
            legend = axes[1].legend(
                handles,
                labels,
                handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                **legend_kwargs,
            )
        else:
            legend = axes[1].legend(handles=handles, **legend_kwargs)
        for text in legend.get_texts():
            text.set_color(_INK)

    def _draw_disconnection(self, fig: plt.Figure, spec: SubplotSpec) -> None:
        """Four thresholded methods, grouped under their family brackets."""
        grid = spec.subgridspec(
            2,
            len(_DISC_WIDTHS),
            height_ratios=[0.22, 1.0],
            width_ratios=_DISC_WIDTHS,
            wspace=0.0,
            hspace=0.08,
        )
        brackets = (
            (0, 3, "proximity"),
            (4, 7, "similarity"),
        )
        for start, stop, family in brackets:
            ax = fig.add_subplot(grid[0, start:stop])
            ax.set_gid(f"bracket-{family}")
            self._paint_family_bracket(ax, view_name(family), view_color(family))
        for slot in range(len(_DISC_WIDTHS)):
            if slot in _DISC_SLOTS or slot >= 8:
                continue
            gap = fig.add_subplot(grid[1, slot])
            gap.set_axis_off()
            gap.set_gid(f"disc-gap-{slot}")
        method_axes: list[plt.Axes] = []
        for col, (family, method) in enumerate(_THRESHOLD_METHODS):
            ax = fig.add_subplot(grid[1, _DISC_SLOTS[col]])
            ax.set_gid(f"disc-{method}")
            values, texts = self._method_matrix(method)
            self._paint_heatmap(
                ax,
                values,
                texts,
                mask=None,
                cmap=_DISC_CMAP,
                norm=_DISC_NORM,
                outline=False,
                fontsize=7.5,
                value_white_above=_DISC_WHITE_ABOVE,
                frame=True,
            )
            self._decorate_heatmap(ax, show_y=col == 0, show_x=True)
            note = format_slcc_note(
                [self.data.method_cell(n, "0", method).s_lcc for n in _N_DISPLAY]
            )
            ax.set_title(
                method,
                fontsize=7.4,
                color=view_color(family),
                pad=12.0,
            )
            ax.text(
                0.5,
                1.015,
                note,
                transform=ax.transAxes,
                ha="center",
                va="baseline",
                fontsize=6.8,
                color=_NOTE_GRAY,
                clip_on=False,
                zorder=6,
            )
            if col == 0:
                ax.text(
                    -0.04,
                    1.015,
                    "0 dB:",
                    transform=ax.transAxes,
                    ha="right",
                    va="baseline",
                    fontsize=6.8,
                    color=_NOTE_GRAY,
                    clip_on=False,
                    zorder=6,
                )
            method_axes.append(ax)
            if col == 0:
                self._panel_letter(ax, "(c)", x=-0.34, y=1.48)
        self._span_xlabel(method_axes[0], method_axes[3], r"SNR (dB)")
        summary = fig.add_subplot(grid[1, 8])
        summary.set_gid("disc-summary")
        self._paint_summary(summary)
        cax = fig.add_subplot(grid[1, 9])
        cax.set_gid("disc-colorbar")
        cax.set_box_aspect((3.0 / 4.0) / _DISC_WIDTHS[-1])
        self._paint_colorbar(
            cax,
            _DISC_CMAP,
            _DISC_NORM,
            (0.0, 0.5, 1.0),
            ("0", "0.5", "1"),
            r"$r_{\mathrm{disc}}$",
        )

    def _phase_matrix(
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
                row_text.append(format_macro_f1_cell(cell.macro_f1))
                mask[i, j] = cell.above_envelope
            texts.append(row_text)
        return values, texts, mask

    def _disc_matrix(self, family: str) -> tuple[np.ndarray, list[list[str]]]:
        values = np.zeros((len(_N_DISPLAY), len(_SNR_DISPLAY)), dtype=float)
        texts: list[list[str]] = []
        for i, n in enumerate(_N_DISPLAY):
            row_text: list[str] = []
            for j, snr in enumerate(_SNR_DISPLAY):
                cell = self.data.disconnection_cell(n, snr, family)
                values[i, j] = cell.value
                row_text.append(format_disc(cell.rate))
            texts.append(row_text)
        return values, texts

    def _method_matrix(self, method: str) -> tuple[np.ndarray, list[list[str]]]:
        values = np.zeros((len(_N_DISPLAY), len(_SNR_DISPLAY)), dtype=float)
        texts: list[list[str]] = []
        for i, n in enumerate(_N_DISPLAY):
            row_text: list[str] = []
            for j, snr in enumerate(_SNR_DISPLAY):
                cell = self.data.method_cell(n, snr, method)
                values[i, j] = cell.value
                row_text.append(format_rate_cell(cell.rate))
            texts.append(row_text)
        return values, texts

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
                row_text.append(format_compact_signed(exact))
            texts.append(row_text)
        return values, texts

    def _paint_heatmap(
        self,
        ax: plt.Axes,
        values: np.ndarray,
        texts: list[list[str]],
        mask: np.ndarray | None,
        cmap: LinearSegmentedColormap,
        norm: Normalize,
        *,
        outline: bool,
        fontsize: float,
        value_white_above: float | None = None,
        frame: bool = False,
    ) -> None:
        rows, cols = values.shape
        for i in range(rows):
            for j in range(cols):
                rgba = cmap(norm(float(values[i, j])))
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
                if value_white_above is None:
                    color = _text_color(rgba)
                elif float(values[i, j]) >= value_white_above:
                    color = "white"
                else:
                    color = _DISC_DARK
                ax.text(
                    j,
                    i,
                    texts[i][j],
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    fontweight="normal",
                    color=color,
                    zorder=5,
                    clip_on=False,
                )
        if outline and mask is not None:
            segments = envelope_segments(mask)
            if segments:
                # White halo under a dark stroke, as in the Fig. 3(a) callouts,
                # so the operating-envelope border stays visible on 0.90–1.00 cells.
                ax.add_collection(
                    LineCollection(
                        segments,
                        colors="white",
                        linewidths=3.6,
                        zorder=4,
                        capstyle="projecting",
                        joinstyle="miter",
                    )
                )
                ax.add_collection(
                    LineCollection(
                        segments,
                        colors=_BORDER_INK,
                        linewidths=1.15,
                        zorder=5,
                        capstyle="projecting",
                        joinstyle="miter",
                    )
                )
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_box_aspect(rows / cols)
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(frame)
            if frame:
                spine.set_color(_FRAME)
                spine.set_linewidth(0.6)
                spine.set_zorder(6)

    def _paint_colorbar(
        self,
        ax: plt.Axes,
        cmap: LinearSegmentedColormap,
        norm: Normalize,
        ticks: tuple[float, ...],
        ticklabels: tuple[str, ...],
        label: str,
        title: str | None = None,
    ) -> None:
        """Draw a vector colorbar. ``fig.colorbar`` would embed a raster image."""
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
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.tick_params(axis="y", labelsize=7.2, length=2.2, width=0.4, colors=_INK, pad=1.5)
        ax.tick_params(axis="x", length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.45)
        ax.set_ylabel(label, fontsize=7.4, color=_INK, labelpad=2)
        if title is not None:
            ax.set_title(title, fontsize=7.2, color=_INK, pad=3.0)

    def _decorate_heatmap(
        self,
        ax: plt.Axes,
        *,
        show_y: bool,
        show_x: bool,
        row_tag: str | None = None,
    ) -> None:
        ax.set_xticks(list(range(len(_SNR_DISPLAY))))
        ax.set_yticks(list(range(len(_N_DISPLAY))))
        ax.set_xticklabels([snr_label(snr) for snr in _SNR_DISPLAY])
        ax.set_yticklabels([str(n) for n in _N_DISPLAY])
        ax.tick_params(
            axis="x",
            which="both",
            length=0,
            labelsize=7.5,
            pad=1.2,
            colors=_INK,
            labelbottom=show_x,
        )
        ax.tick_params(
            axis="y",
            which="both",
            length=0,
            labelsize=7.5,
            pad=1.2,
            colors=_INK,
            labelleft=show_y,
        )
        if show_y:
            ax.set_ylabel("N", fontsize=8.0, color=_INK, labelpad=6)
            if row_tag is not None:
                ax.text(
                    -0.92,
                    0.5,
                    row_tag,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=_INK,
                    clip_on=False,
                    zorder=6,
                )
        if not show_x:
            ax.tick_params(axis="x", labelbottom=False)

    def _matched_curve(self, n: int, model: str) -> tuple[MatchedCardinalityCell, ...] | None:
        """Full-group Topo-4 curve across the four displayed SNR values."""
        points: list[MatchedCardinalityCell] = []
        for snr in _SNR_DISPLAY:
            cell = self.data.matched_cell(n, snr, "Full", model)
            if cell is None:
                return None
            points.append(cell)
        return tuple(points)

    def _paint_matched_band(self, ax: plt.Axes, n: int, x: np.ndarray) -> None:
        """Draw the RF Topo-4 median and its interquartile band when the control exists."""
        curve = self._matched_curve(n, _RF)
        if curve is None:
            return
        q25 = [cell.q25_value for cell in curve]
        q75 = [cell.q75_value for cell in curve]
        median = [cell.median_value for cell in curve]
        ax.fill_between(x, q25, q75, color=_MATCHED_COLOR, alpha=0.18, linewidth=0, zorder=2)
        ax.plot(
            x,
            median,
            color=_MATCHED_COLOR,
            linestyle="-",
            linewidth=1.15,
            marker="D",
            markersize=3.6,
            markerfacecolor=_MATCHED_COLOR,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4,
        )

    def _paint_ablation(self, ax: plt.Axes, n: int) -> None:
        ax.axhspan(0.34, 0.80, color="#f6f0e8", zorder=0)
        ax.axhline(0.80, color="#8d8478", linewidth=0.7, linestyle=(0, (2.2, 1.5)), zorder=1)
        x = np.arange(len(_SNR_DISPLAY), dtype=float)
        y_topo = [self.data.phase_cell(n, snr, _TOPO, _RF).value for snr in _SNR_DISPLAY]
        y_spec = [self.data.phase_cell(n, snr, _SPEC, _RF).value for snr in _SNR_DISPLAY]
        ax.fill_between(x, y_spec, y_topo, color=_TOPO_COLOR, alpha=0.16, linewidth=0, zorder=2)
        for kind in _KINDS:
            y = [self.data.phase_cell(n, snr, kind, _RF).value for snr in _SNR_DISPLAY]
            # At N=1000 and 0 dB the Topo-4 diamond (0.518) sits on the
            # Spectral-4 circle (0.531). The white edge and a higher zorder
            # keep that circle readable on top of the diamond.
            marker_z = 5 if n == 1000 and kind == _SPEC else 3
            ax.plot(
                x,
                y,
                color=kind_color(kind),
                linestyle="-",
                linewidth=1.2,
                marker="o",
                markersize=4.3,
                markerfacecolor=kind_color(kind),
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=marker_z,
            )
        self._paint_matched_band(ax, n, x)
        self._ablation_note(ax, n)
        ax.set_xlim(-0.22, 3.22)
        ax.set_ylim(0.38, 1.06)
        ax.set_xticks(list(x))
        ax.set_xticklabels([snr_label(snr) for snr in _SNR_DISPLAY])
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(r"SNR (dB)", fontsize=8.0, color=_INK, labelpad=1)
        ax.set_title(rf"$N={n}$", fontsize=8.0, color=_INK, pad=2.0)
        if n == 500:
            ax.set_ylabel("Macro-F1", fontsize=8.0, color=_INK, labelpad=2)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(axis="both", labelsize=7.4, length=2.4, width=0.45, colors=_INK, pad=1.4)
        ax.yaxis.grid(True, linestyle=":", color="#e3e3e3", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        self._despine(ax)

    def _ablation_note(self, ax: plt.Axes, n: int) -> None:
        """Place the Section 4.5 callout in the empty part of the failure band."""
        if n == 1500:
            clean = format_gap(
                self.data.phase_cell(n, "inf", _TOPO, _RF).macro_f1,
                self.data.phase_cell(n, "inf", _SPEC, _RF).macro_f1,
            )
            noisy = format_gap(
                self.data.phase_cell(n, "0", _TOPO, _RF).macro_f1,
                self.data.phase_cell(n, "0", _SPEC, _RF).macro_f1,
            )
            lines = [f"Topo-10: {clean} $\\rightarrow$ {noisy}"]
            clean_matched = self.data.matched_cell(n, "inf", "Full", _RF)
            noisy_matched = self.data.matched_cell(n, "0", "Full", _RF)
            if (
                clean_matched is not None
                and noisy_matched is not None
                and clean_matched.gap
                and noisy_matched.gap
            ):
                topo4_clean = format_stored_gap(clean_matched.gap)
                topo4_noisy = format_stored_gap(noisy_matched.gap)
                lines.append(f"Topo-4:  {topo4_clean} $\\rightarrow$ {topo4_noisy}")
            ax.text(
                0.08,
                0.48,
                "\n".join(lines),
                ha="left",
                va="center",
                fontsize=6.6,
                fontweight="bold",
                color=_INK,
                linespacing=1.15,
                zorder=5,
            )
            return
        snr = self._first_snr_below(n, _SPEC, _RF)
        if snr in {None, "inf"}:
            return
        if not self.data.phase_cell(n, snr, _TOPO, _RF).above_envelope:
            return
        ax.text(
            0.08,
            0.50,
            f"spectral $< 0.80$\nfrom {snr} dB",
            ha="left",
            va="center",
            fontsize=7.0,
            color=_SPEC_COLOR,
            linespacing=1.05,
            zorder=5,
        )

    def _first_snr_below(self, n: int, view: str, model: str) -> str | None:
        for snr in _SNR_DISPLAY:
            if not self.data.phase_cell(n, snr, view, model).above_envelope:
                return snr
        return None

    def _span_xlabel(self, ax_left: plt.Axes, ax_right: plt.Axes, text: str) -> None:
        """Center an x-axis label on the span of two heatmap axes.

        The label is stored on ``ax_left`` so overlap checks see it, and its
        x is the midpoint of the two axes in that axis's coordinate system.
        For the four equal panel-(c) blocks that midpoint falls on the
        boundary between Proximity and Transition.
        """
        left = ax_left.get_position()
        right = ax_right.get_position()
        center = 0.5 * (left.x0 + right.x1)
        x_axes = (center - left.x0) / left.width
        ax_left.text(
            x_axes,
            -0.22,
            text,
            transform=ax_left.transAxes,
            ha="center",
            va="top",
            fontsize=8.0,
            color=_INK,
            clip_on=False,
            zorder=6,
        )

    def _paint_family_bracket(self, ax: plt.Axes, label: str, color: str) -> None:
        """Family name and a bracket spanning the two method columns beneath it."""
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_axis_off()
        ax.plot(
            [0.012, 0.012, 0.988, 0.988],
            [0.28, 0.58, 0.58, 0.28],
            color=color,
            lw=1.15,
            solid_capstyle="butt",
            clip_on=False,
            zorder=2,
        )
        ax.text(
            0.50,
            0.66,
            label,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=color,
            clip_on=False,
            zorder=3,
        )

    def _paint_border_key(self, ax: plt.Axes) -> None:
        """Envelope key in the title band of the last heatmap, beside the colorbar.

        A title on the narrow colorbar axis spills past the figure edge and
        widens the PDF, which LaTeX then scales down.
        """
        ax.text(
            1.02,
            1.16,
            "Border:\n" + r"$\geq 0.80$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.2,
            color=_INK,
            linespacing=1.0,
            clip_on=False,
            zorder=6,
        )

    def _paint_summary(self, ax: plt.Axes) -> None:
        """Connected-method and spectral-NaN note beside the method maps."""
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.add_patch(
            Rectangle(
                (0.02, 0.015),
                0.96,
                0.97,
                facecolor="#fbfbfb",
                edgecolor="#8d8d8d",
                linewidth=0.7,
                zorder=1,
            )
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("white")
        ax.set_box_aspect(_SUMMARY_BOX_ASPECT)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        lines = (
            (0.86, r"$r_{\mathrm{NaN}}^{(\mathrm{spec})} = 0.0000$"),
            (0.69, "in all 12 cells"),
            (0.52, "Connected methods"),
            (0.39, "NVG, HVG, STN, OPN"),
            (0.26, r"$r_{\mathrm{disc}} = 0.00$"),
            (0.13, "everywhere"),
        )
        for y, line in lines:
            ax.text(
                0.50,
                y,
                line,
                ha="center",
                va="center",
                fontsize=6.6,
                color=_INK,
                clip_on=False,
                zorder=3,
            )

    def _panel_letter(self, ax: plt.Axes, letter: str, x: float = 0.0, y: float = 1.16) -> None:
        ax.text(
            x,
            y,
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
            ax.spines[side].set_linewidth(0.55)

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
