"""Manuscript Figure 2 and supplementary Figure S8.

Figure 2 has three panels. Panel (a) is the unsupervised PCA of the
standardized 105-descriptor matrix at N=1500, SNR=20 dB, R=20, with the
global Silhouette written inside the axes and the four dominant loadings
drawn in a compass in the empty lower-left quadrant. Panel (b) is the annotated
row-normalized full Random Forest confusion matrix. Panel (c) is the cached
N×SNR difficulty curve. Figure S8 holds the four single-family confusion
matrices that used to share the main-text figure.

All numbers are read from the evaluation-cell cache. PCA is recomputed from
the stored feature matrix (StandardScaler + PCA); graphs and classifiers
are not refit.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from scipy.stats import chi2
from sklearn.covariance import EmpiricalCovariance

from tsg.audit.artifacts import load_features_npz
from tsg.audit.config import AuditConfig
from tsg.audit.geometry import analyze_geometry
from tsg.audit.information import DYNAMIC_GROUPS
from tsg.audit.plotting import FAMILY_COLORS, REGIME_COLORS
from tsg.audit.publication_labels import (
    FAMILY_PUBLICATION_ORDER,
    REGIME_PUBLICATION_ORDER,
    family_label,
    feature_axis_label,
    regime_label,
)

logger = logging.getLogger(__name__)

_INK = "#222222"
_FONT = "DejaVu Sans"
_FULL = "#222222"
_REFERENCE = "#666666"
_PANEL_X = 0.010
# Shared upper-row frame. Both data boxes use this height and this bottom.
_ROW_BOTTOM = 5.42
_ROW_HEIGHT = 2.68
# Drawn lengths. Tick labels drop N=750 because "750" and "1000" collide
# inside a subpanel only ~2 in wide; the marker at 750 is still plotted.
_LENGTH_TICKS: tuple[int, ...] = (250, 500, 1000, 1500)
# Circle, triangle, square, diamond: stochastic, chaotic flows, discrete maps,
# quasiperiodic / regime switching. Colors stay the regime palette.
_GROUP_MARKERS: dict[str, str] = {
    "stochastic": "o",
    "chaotic_flows": "^",
    "discrete_maps": "s",
    "structured_other": "D",
}
_ELLIPSE_95 = float(np.sqrt(chi2.ppf(0.95, df=2)))
# One permutation of the 240 realizations, so neither regime is painted
# entirely above the others.
POINT_DRAW_SEED = 42
# Persistent fBm shares the blue range with neighboring Brownian motion, and
# the full logistic map shares the red range with neighboring Hénon. Their
# outlines are dashed; the partner in each pair stays solid.
_DASHED_ELLIPSE_REGIMES = frozenset({"fbm_persistent", "logistic"})
# Empty lower-left of this cell: PC1 in [-9.5, -4.5], PC2 in [-10.5, -5.5].
# The longest loading reaches the compass radius; the others keep their
# relative length. Directions are the PC1–PC2 loading vectors, unchanged.
_COMPASS_ORIGIN = np.array([-7.40, -8.25])
_COMPASS_RADIUS = 2.05

# Publication order, then the full matrix. Matches Table 2, not the
# internal difficulty-curve column order.
_VIEWS: tuple[str, ...] = (*FAMILY_PUBLICATION_ORDER, "full")
_MODELS: tuple[str, ...] = ("random_forest", "logistic")
_SNR_ORDER: tuple[str, ...] = ("inf", "20", "10")
_LENGTHS: tuple[int, ...] = (250, 500, 750, 1000, 1500)

# Table 4 Panel A, primary cell, printed to three decimals.
# (view, model) -> (Macro-F1, OOF CI low, OOF CI high).
TABLE4_PANEL_A: dict[tuple[str, str], tuple[float, float, float]] = {
    ("visibility", "random_forest"): (0.915, 0.879, 0.949),
    ("visibility", "logistic"): (0.891, 0.855, 0.930),
    ("proximity", "random_forest"): (0.870, 0.830, 0.909),
    ("proximity", "logistic"): (0.831, 0.791, 0.874),
    ("transition", "random_forest"): (0.823, 0.785, 0.872),
    ("transition", "logistic"): (0.727, 0.689, 0.777),
    ("similarity", "random_forest"): (0.840, 0.796, 0.889),
    ("similarity", "logistic"): (0.869, 0.831, 0.913),
    ("full", "random_forest"): (0.929, 0.898, 0.963),
    ("full", "logistic"): (0.931, 0.896, 0.961),
}

# Prefer the global algebraic-connectivity symbol when PC loadings tie.
_LAMBDA_TIE: dict[str, int] = {
    "lambda2_g": 0,
    "lambda2_lcc": 1,
    "lambda2_tilde": 2,
}

_METRICS = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/metrics.json"
)
_FEATURES = Path(
    "outputs/n1500_snr20_bundle/reports/phase2_hard_frontiers/data/features_clean.npz"
)
_CURVE = Path(
    "outputs/n1500_snr20_bundle/paper_bundle/tables/b3_hard_difficulty_curve.csv"
)


@dataclass(frozen=True)
class Figure2Style:
    """Page geometry for the single-column ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches before ``bbox_inches='tight'``.
    pad_inches
        Outer padding passed to ``savefig``.
    dpi
        Raster resolution of the confusion heatmaps. Text and lines stay vector.
    """

    width_in: float = 8.10
    height_in: float = 8.52
    pad_inches: float = 0.06
    dpi: int = 300


@dataclass(frozen=True)
class _Score:
    view: str
    model: str
    macro_f1: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class Figure2Data:
    """Cached inputs for manuscript Figure 2.

    Attributes
    ----------
    embedding
        Rows of PC1, PC2, and the regime id. One row per realization.
    explained
        Fractions of variance on PC1 and PC2, in that order.
    loadings
        Descriptor loadings with columns ``PC1`` and ``PC2``.
    silhouette
        Global Silhouette on the standardized 105-descriptor matrix.
    scores
        Table 4 Panel A points, already rounded to the printed decimals.
    confusion
        View name to a row-normalized confusion matrix in Table 1 order.
        Rows are the true regime and columns the predicted regime.
    curve
        Difficulty grid with canonical ``snr`` tokens and integer ``n_steps``.
    """

    embedding: pd.DataFrame
    explained: tuple[float, float]
    loadings: pd.DataFrame
    silhouette: float
    scores: tuple[_Score, ...]
    confusion: dict[str, pd.DataFrame]
    curve: pd.DataFrame


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _view_color(view: str) -> str:
    if view == "full":
        return _FULL
    return FAMILY_COLORS[view]


def _view_name(view: str) -> str:
    if view == "full":
        return "Full"
    return family_label(view)


def _snr_token(value: object) -> str:
    text = str(value).strip().lower()
    if text in {"inf", "infinity", "+inf", "∞"}:
        return "inf"
    number = float(value)
    if np.isinf(number):
        return "inf"
    if float(number).is_integer():
        return str(int(number))
    return str(number)


def _snr_label(token: str) -> str:
    if token == "inf":
        return r"$\mathrm{SNR}=\infty$"
    return rf"$\mathrm{{SNR}}={token}\,\mathrm{{dB}}$"


def select_dominant_loadings(loadings: pd.DataFrame) -> tuple[str, ...]:
    """Return the leading PC1–PC2 loading of each TS2G family.

    Exact ties keep the global ``lambda2_g`` symbol ahead of its LCC and
    normalized twins, which are the same arrow on this cell.

    Parameters
    ----------
    loadings
        Index of ``{family}__{method}__{descriptor}`` and columns ``PC1``,
        ``PC2``.

    Returns
    -------
    tuple of str
        One feature id per family that is present, in Table 2 order.
    """
    if not {"PC1", "PC2"}.issubset(loadings.columns):
        raise ValueError("loadings require PC1 and PC2 columns")
    chosen: list[str] = []
    for family in FAMILY_PUBLICATION_ORDER:
        names = [
            str(name)
            for name in loadings.index
            if str(name).split("__", 1)[0] == family
        ]
        if not names:
            continue
        best_name = ""
        best_key: tuple[float, int, str] | None = None
        for name in names:
            score = float(
                np.hypot(float(loadings.at[name, "PC1"]), float(loadings.at[name, "PC2"]))
            )
            descriptor = name.split("__")[-1]
            key = (-score, _LAMBDA_TIE.get(descriptor, 5), name)
            if best_key is None or key < best_key:
                best_key = key
                best_name = name
        chosen.append(best_name)
    return tuple(chosen)


def point_draw_order(n_points: int) -> np.ndarray:
    """Return a deterministic shuffle of ``n_points`` row positions.

    Parameters
    ----------
    n_points
        Number of realizations to permute. The main panel passes 240.

    Returns
    -------
    numpy.ndarray
        Integer positions into the embedding, drawn in that order.
    """
    if n_points < 0:
        raise ValueError(f"n_points must be non-negative, got {n_points}")
    return np.random.default_rng(POINT_DRAW_SEED).permutation(n_points)


def _with_alpha(color: str, alpha: float) -> tuple[float, float, float, float]:
    red, green, blue = to_rgb(color)
    return (float(red), float(green), float(blue), float(alpha))


def _ellipse_linestyle(regime: str) -> str | tuple[int, tuple[float, float]]:
    """Dash outlines that share a hue with a neighboring regime."""
    if regime in _DASHED_ELLIPSE_REGIMES:
        return (0, (2.2, 1.15))
    return "solid"


def _ellipse_95(
    axis: Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    *,
    regime: str,
) -> None:
    """Add a light 95% ellipse with a crisp outline.

    Fill and stroke do not share one alpha: the interior stays faint and
    the contour stays readable. Neighbors in the same hue use a dashed stroke.
    """
    if len(x) < 3:
        return
    cov = EmpiricalCovariance().fit(np.column_stack([x, y])).covariance_
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    theta = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    width, height = 2.0 * _ELLIPSE_95 * np.sqrt(np.maximum(vals, 0.0))
    axis.add_patch(
        Ellipse(
            xy=(float(np.mean(x)), float(np.mean(y))),
            width=float(width),
            height=float(height),
            angle=theta,
            facecolor=_with_alpha(color, 0.06),
            edgecolor=_with_alpha(color, 0.80),
            linewidth=1.1,
            linestyle=_ellipse_linestyle(regime),
            zorder=2,
        )
    )


def _scatter_shuffled(
    axis: Axes,
    frame: pd.DataFrame,
    *,
    size: float,
    alpha: float,
) -> None:
    """Draw one point at a time in :func:`point_draw_order`.

    A single regime loop would paint later regimes over earlier ones.
    Interleaving the  realizations keeps every class visible in the core.
    """
    if frame.empty:
        return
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
            s=size,
            marker=_regime_marker(regime),
            c=REGIME_COLORS.get(regime, _INK),
            alpha=alpha,
            linewidths=0.0,
            zorder=3,
        )


def _scatter_centroids(axis: Axes, frame: pd.DataFrame, *, size: float) -> None:
    """Draw one large marker at each regime mean, above the cloud."""
    for regime, block in frame.groupby("regime", sort=False):
        axis.scatter(
            [float(block["PC1"].mean())],
            [float(block["PC2"].mean())],
            s=size,
            marker=_regime_marker(str(regime)),
            c=REGIME_COLORS.get(str(regime), _INK),
            edgecolors="#333333",
            linewidths=0.75,
            zorder=4,
        )


def _regime_marker(regime: str) -> str:
    """Marker shape of the dynamic macro-group that contains ``regime``."""
    for group, members in DYNAMIC_GROUPS.items():
        if regime in members:
            return _GROUP_MARKERS[group]
    return "o"


def _text_on_blues(percent: float) -> str:
    """Black or white digits on the Blues scale, ``percent`` in 0–100."""
    rgba = plt.get_cmap("Blues")(float(np.clip(percent, 0.0, 100.0)) / 100.0)
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return "white" if luminance < 0.55 else _INK


def _relative_luminance(rgb: tuple[float, ...]) -> float:
    """WCAG relative luminance of an sRGB triple in 0–1."""

    def _linear(channel: float) -> float:
        if channel <= 0.04045:
            return channel / 12.92
        return ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (_linear(float(channel)) for channel in rgb[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _text_on_blues_wcag(percent: float) -> str:
    """Choose ink by WCAG contrast against the Blues cell fill.

    Mid-scale recalls such as 55% and 60% stay near-black so they remain
    readable on light–medium blue; white is reserved for the darkest cells.
    """
    rgba = plt.get_cmap("Blues")(float(np.clip(percent, 0.0, 100.0)) / 100.0)
    luminance = _relative_luminance(tuple(float(channel) for channel in rgba[:3]))
    contrast_black = (luminance + 0.05) / 0.05
    contrast_white = 1.05 / (luminance + 0.05)
    return "white" if contrast_white > contrast_black else _INK


def _draw_confusion_hairlines(
    axis: Axes,
    n_rows: int,
    n_cols: int,
    *,
    color: str = "#e6ebf0",
    linewidth: float = 0.45,
) -> None:
    """Subtle cell boundaries so off-diagonal recalls align with columns 1–12."""
    for edge in range(1, n_cols):
        axis.plot(
            [edge - 0.5, edge - 0.5],
            [-0.5, n_rows - 0.5],
            color=color,
            lw=linewidth,
            zorder=1.5,
            solid_capstyle="butt",
            clip_on=False,
        )
    for edge in range(1, n_rows):
        axis.plot(
            [-0.5, n_cols - 0.5],
            [edge - 0.5, edge - 0.5],
            color=color,
            lw=linewidth,
            zorder=1.5,
            solid_capstyle="butt",
            clip_on=False,
        )


def _style_axis(axis: Axes) -> None:
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color(_INK)
        axis.spines[spine].set_linewidth(0.6)
    axis.tick_params(colors=_INK, width=0.5, length=3)


def _keep_ticks_inside(axis: Axes, *, which: str) -> None:
    """Drop major ticks that sit outside the view and spill past the spine."""
    if which in {"x", "both"}:
        lo, hi = sorted(axis.get_xlim())
        axis.set_xticks([tick for tick in axis.get_xticks() if lo - 1e-6 <= tick <= hi + 1e-6])
    if which in {"y", "both"}:
        lo, hi = sorted(axis.get_ylim())
        axis.set_yticks([tick for tick in axis.get_yticks() if lo - 1e-6 <= tick <= hi + 1e-6])


def _require(path: Path) -> Path:
    resolved = _repo_root() / path
    if not resolved.is_file():
        raise FileNotFoundError(f"Figure 2 cache is missing: {resolved}")
    return resolved


def _rounded_score(mean: float, low: float, high: float, key: tuple[str, str]) -> _Score:
    published = TABLE4_PANEL_A[key]
    got = (round(float(mean), 3), round(float(low), 3), round(float(high), 3))
    if got != published:
        raise ValueError(
            f"Table 4 Panel A mismatch for {key[0]} / {key[1]}: "
            f"cache rounds to {got}, table prints {published}"
        )
    if not published[1] <= published[0] <= published[2]:
        raise ValueError(f"Interval does not cover the point estimate for {key}")
    return _Score(
        view=key[0],
        model=key[1],
        macro_f1=published[0],
        ci_low=published[1],
        ci_high=published[2],
    )


def _validate_confusion(confusion: dict[str, pd.DataFrame]) -> None:
    """Require true-regime rows, not predicted-regime columns, to sum to 100%."""
    for view, matrix in confusion.items():
        percent = matrix.to_numpy(dtype=float) * 100.0
        if not np.allclose(percent.sum(axis=1), 100.0):
            raise ValueError(f"{view} confusion rows do not sum to 100%")
    full = confusion["full"]
    full_percent = full.to_numpy(dtype=float) * 100.0
    if np.allclose(full_percent.sum(axis=0), 100.0):
        raise ValueError("Full RF confusion is transposed: columns sum to 100%")
    checks = {
        ("brownian", "fbm_persistent"): 0.20,
        ("fbm_persistent", "brownian"): 0.20,
        ("arma_correlated", "arma_correlated"): 0.75,
        ("regime_switching", "regime_switching"): 0.85,
    }
    for (true, pred), expected in checks.items():
        got = float(full.loc[true, pred])
        if abs(got - expected) > 1e-6:
            raise ValueError(
                f"Full RF confusion {true} → {pred} is {got:.4f}, expected {expected:.2f}"
            )
    lorenz = full.loc["lorenz"].to_numpy(dtype=float)
    if abs(float(full.loc["lorenz", "lorenz"]) - 1.0) > 1e-6 or abs(float(lorenz.sum()) - 1.0) > 1e-6:
        raise ValueError("Lorenz flow row is not a pure 100% recall")


# Sanitized per-family widths of the primary-cell 105-descriptor panel.
_FAMILY_DESCRIPTOR_COUNTS: dict[str, int] = {
    "visibility": 24,
    "proximity": 28,
    "transition": 26,
    "similarity": 27,
}


def validate_figure_s8(
    confusion: dict[str, pd.DataFrame],
    *,
    critical_pair_details: dict | None = None,
    macro_f1: dict[str, float] | None = None,
) -> dict[str, object]:
    """Assert the four family RF matrices against Section 4.1 / Fig. S3 anchors.

    Parameters
    ----------
    confusion
        View name to row-normalized OOF confusion (true regime as row).
    critical_pair_details
        Optional ``metrics.json`` block used by Fig. S3(a). When given, the
        20 family--pair mutual rates must match exactly.
    macro_f1
        Optional view → Macro-F1 from the same OOF cache. When given, values
        must round to Table 4 Panel A.

    Returns
    -------
    dict
        Compact validation summary for logging / CLI printout.
    """
    order = list(REGIME_PUBLICATION_ORDER)
    summary: dict[str, object] = {
        "row_sums_100": {},
        "multiples_of_5pct": {},
        "anchors": {},
        "macro_f1_vs_table4": {},
        "mutual_family_pair_points": None,
    }
    for view in FAMILY_PUBLICATION_ORDER:
        matrix = confusion[view].loc[order, order]
        percent = matrix.to_numpy(dtype=float) * 100.0
        row_sums = percent.sum(axis=1)
        assert np.allclose(row_sums, 100.0), f"{view}: rows do not sum to 100%"
        rem = np.round(percent % 5.0, 10)
        assert np.allclose(rem, 0.0), f"{view}: cells are not exact multiples of 5%"
        summary["row_sums_100"][view] = True  # type: ignore[index]
        summary["multiples_of_5pct"][view] = True  # type: ignore[index]

    sim = confusion["similarity"]
    sim_fp_bm = float(sim.loc["fbm_persistent", "brownian"])
    sim_bm_fp = float(sim.loc["brownian", "fbm_persistent"])
    assert abs(sim_fp_bm - 0.35) < 1e-12
    assert abs(sim_bm_fp - 0.30) < 1e-12
    summary["anchors"]["similarity_fbm_brownian"] = {  # type: ignore[index]
        "fbm_persistent->brownian_pct": 100.0 * sim_fp_bm,
        "brownian->fbm_persistent_pct": 100.0 * sim_bm_fp,
        "mutual_mean_pct": 50.0 * (sim_fp_bm + sim_bm_fp),
    }

    trans = confusion["transition"]
    tr_arma_lorenz = float(trans.loc["arma_correlated", "lorenz"])
    tr_lorenz_arma = float(trans.loc["lorenz", "arma_correlated"])
    tr_regime = float(trans.loc["regime_switching", "regime_switching"])
    assert abs(tr_arma_lorenz - 0.10) < 1e-12
    assert abs(tr_lorenz_arma - 0.05) < 1e-12
    assert abs(tr_regime - 0.40) < 1e-12
    summary["anchors"]["transition"] = {  # type: ignore[index]
        "arma_correlated->lorenz_pct": 100.0 * tr_arma_lorenz,
        "lorenz->arma_correlated_pct": 100.0 * tr_lorenz_arma,
        "mutual_mean_pct": 50.0 * (tr_arma_lorenz + tr_lorenz_arma),
        "regime_switching_recall_pct": 100.0 * tr_regime,
    }

    if critical_pair_details is not None:
        checked = 0
        for pair, by_view in critical_pair_details.items():
            left, right = pair.split("__", 1)
            for view in FAMILY_PUBLICATION_ORDER:
                matrix = confusion[view]
                rate = 0.5 * (
                    float(matrix.loc[left, right]) + float(matrix.loc[right, left])
                )
                cached = float(by_view[view]["random_forest"]["confusion_rate"])
                assert abs(rate - cached) < 1e-12, (
                    f"Fig. S3(a) mutual rate mismatch for {pair}/{view}: "
                    f"{rate:.12f} vs {cached:.12f}"
                )
                checked += 1
        assert checked == 20, f"Expected 20 family--pair points, got {checked}"
        summary["mutual_family_pair_points"] = checked

    if macro_f1 is not None:
        for view in FAMILY_PUBLICATION_ORDER:
            got = round(float(macro_f1[view]), 3)
            expected = TABLE4_PANEL_A[(view, "random_forest")][0]
            assert got == expected, (
                f"Macro-F1 {view}: cache rounds to {got}, Table 4 Panel A has {expected}"
            )
            summary["macro_f1_vs_table4"][view] = got  # type: ignore[index]

    for value in (55.0, 60.0):
        assert _text_on_blues_wcag(value) == _INK, (
            f"WCAG contrast for {value:g}% must be dark ink, got "
            f"{_text_on_blues_wcag(value)!r}"
        )
    summary["contrast_55_60"] = _INK
    summary["descriptor_counts"] = dict(_FAMILY_DESCRIPTOR_COUNTS)
    return summary


def load_figure2_data() -> Figure2Data:
    """Load the primary-cell cache and check it against Table 4 Panel A.

    Returns
    -------
    Figure2Data
        Embedding, loadings, rounded ablation scores, confusion, and the
        difficulty curve.

    Raises
    ------
    FileNotFoundError
        If the evaluation-cell cache is not on disk.
    ValueError
        If a cached number does not round to the printed table, or if the
        full-matrix confusion misses the Section 4.1 recalls.
    """
    metrics_path = _require(_METRICS)
    features_path = _require(_FEATURES)
    curve_path = _require(_CURVE)
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = payload["config"]
    if int(config["n_steps"]) != 1500 or int(config["n_realizations"]) != 20:
        raise ValueError(
            "Figure 2 metrics are not the N=1500, R=20 evaluation cell "
            f"(n_steps={config['n_steps']}, R={config['n_realizations']})"
        )
    loaded = load_features_npz(features_path)
    frame = pd.DataFrame(
        np.asarray(loaded["X"], dtype=float),
        columns=loaded["feature_names"],
    )
    target = pd.Series(loaded["y"], name="regime")
    if frame.shape != (240, 105):
        raise ValueError(f"Expected a 240×105 matrix, got {frame.shape}")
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
    if abs(geometry.silhouette_global - cached_sil) > 1e-8:
        raise ValueError(
            "Recomputed Silhouette does not match the cached geometry "
            f"({geometry.silhouette_global:.6f} vs {cached_sil:.6f})"
        )
    cached_var = payload["geometry"]["explained_variance_ratio"]
    for index in (0, 1):
        if abs(geometry.explained_variance_ratio[index] - float(cached_var[index])) > 1e-8:
            raise ValueError("Recomputed PCA variance does not match the cache")

    curve = pd.read_csv(curve_path)
    curve["snr"] = curve["snr_db"].map(_snr_token)
    curve["n_steps"] = curve["n_steps"].astype(int)
    cell = curve[(curve["n_steps"] == 1500) & (curve["snr"] == "20")]
    scores: list[_Score] = []
    for view in _VIEWS:
        for model in _MODELS:
            hit = cell[(cell["view"] == view) & (cell["model"] == model)]
            if len(hit) != 1:
                raise ValueError(f"Difficulty curve missing {view} / {model}")
            row = hit.iloc[0]
            scores.append(
                _rounded_score(
                    float(row["macro_f1_mean"]),
                    float(row["macro_f1_ci_low"]),
                    float(row["macro_f1_ci_high"]),
                    (view, model),
                )
            )
    confusion: dict[str, pd.DataFrame] = {}
    for view_payload in payload["classification"]["views"]:
        if view_payload["model"] != "random_forest":
            continue
        view = str(view_payload["view"])
        # ``to_dict(orient="index")`` stores true regime as the outer key.
        # ``DataFrame(dict)`` would turn those keys into columns and transpose
        # the matrix, so rows would no longer be the true regime.
        matrix = pd.DataFrame.from_dict(
            view_payload["confusion_normalized"],
            orient="index",
        ).astype(float)
        matrix = matrix.loc[list(REGIME_PUBLICATION_ORDER), list(REGIME_PUBLICATION_ORDER)]
        confusion[view] = matrix
    missing = [view for view in _VIEWS if view not in confusion]
    if missing:
        raise ValueError(f"Confusion cache missing views: {missing}")
    _validate_confusion(confusion)
    logger.info(
        "Figure 2 cache: silhouette=%.3f PC1=%.1f%% PC2=%.1f%% full RF=%.3f",
        geometry.silhouette_global,
        100.0 * geometry.explained_variance_ratio[0],
        100.0 * geometry.explained_variance_ratio[1],
        TABLE4_PANEL_A[("full", "random_forest")][0],
    )
    return Figure2Data(
        embedding=geometry.embedding.loc[:, ["PC1", "PC2", "regime"]].copy(),
        explained=(
            float(geometry.explained_variance_ratio[0]),
            float(geometry.explained_variance_ratio[1]),
        ),
        loadings=geometry.loadings.loc[:, ["PC1", "PC2"]].copy(),
        silhouette=float(geometry.silhouette_global),
        scores=tuple(scores),
        confusion=confusion,
        curve=curve,
    )


def _apply_font() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [_FONT]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def _heatmap(
    axis: Axes,
    matrix: pd.DataFrame,
    *,
    annotate: bool,
    fontsize: float,
    text_color=None,
    draw_grid: bool = False,
    grid_color: str = "#e6ebf0",
    grid_linewidth: float = 0.45,
):
    """Draw one row-normalized confusion matrix in percent.

    Parameters
    ----------
    text_color
        Callable ``percent -> color``. Defaults to :func:`_text_on_blues`
        (main-text Fig. 2). Figure S8 passes :func:`_text_on_blues_wcag`.
    draw_grid
        If True, draw hairline cell boundaries for column alignment.

    Raises
    ------
    ValueError
        If a true-regime row does not sum to 100%.
    """
    percent = matrix.to_numpy(dtype=float) * 100.0
    if not np.allclose(percent.sum(axis=1), 100.0):
        raise ValueError("Confusion rows do not sum to 100%")
    image = axis.imshow(
        percent,
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        interpolation="nearest",
        aspect="equal",
        rasterized=True,
        zorder=1,
    )
    if draw_grid:
        _draw_confusion_hairlines(
            axis,
            percent.shape[0],
            percent.shape[1],
            color=grid_color,
            linewidth=grid_linewidth,
        )
    color_fn = text_color if text_color is not None else _text_on_blues
    if annotate:
        for row in range(percent.shape[0]):
            for col in range(percent.shape[1]):
                value = float(percent[row, col])
                if round(value) <= 0:
                    continue
                axis.text(
                    col,
                    row,
                    f"{int(round(value))}",
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color=color_fn(value),
                    fontfamily=_FONT,
                    zorder=2,
                )
    axis.set_xlim(-0.5, percent.shape[1] - 0.5)
    axis.set_ylim(percent.shape[0] - 0.5, -0.5)
    return image


def _matrix_title(axis: Axes, text: str, color: str, *, fontsize: float) -> None:
    axis.text(
        0.5,
        1.02,
        text,
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=color,
        fontfamily=_FONT,
        clip_on=False,
    )


def _save_figure(figure: Figure, path: Path, *, pad_inches: float, dpi: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(
            path,
            format="pdf",
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
            dpi=dpi,
        )
    finally:
        plt.close(figure)
    logger.info("Wrote %s", path)
    return path


class ManuscriptFigure2:
    """Three-panel discriminability figure for Section 4.1."""

    def __init__(
        self,
        data: Figure2Data,
        style: Figure2Style | None = None,
    ) -> None:
        self.data = data
        self.style = style or Figure2Style()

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
        ax_pca, ax_legend = self._add_pca_axes(fig)
        ax_full, colorbar_axis = self._add_confusion_axes(fig)
        difficulty_axes = self._add_difficulty_axes(fig)
        self._draw_pca(ax_pca, ax_legend)
        self._draw_confusion(ax_full, colorbar_axis)
        self._draw_difficulty(difficulty_axes)
        fig.canvas.draw()
        for axis in fig.axes:
            _keep_ticks_inside(axis, which="both")
        self._add_panel_letters(fig, ax_pca, ax_full, difficulty_axes[0])
        logger.info(
            "Built Figure 2 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_2.pdf``.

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

    def _rect(self, x_in: float, y_in: float, w_in: float, h_in: float) -> tuple[float, float, float, float]:
        style = self.style
        return (
            x_in / style.width_in,
            y_in / style.height_in,
            w_in / style.width_in,
            h_in / style.height_in,
        )

    def _add_pca_axes(self, fig: Figure) -> tuple[Axes, Axes]:
        # Tops of (a) and (b) share y = 8.10 in. The regime legend sits
        # under the PC1 label, clear of the difficulty titles.
        ax_pca = fig.add_axes(self._rect(0.74, _ROW_BOTTOM, 3.08, _ROW_HEIGHT))
        ax_legend = fig.add_axes(self._rect(0.40, 4.08, 3.60, 0.92))
        ax_legend.set_axis_off()
        return ax_pca, ax_legend

    def _add_confusion_axes(self, fig: Figure) -> tuple[Axes, Axes]:
        # Same height and the same top and bottom as the PCA axes.
        # The box stays square so aspect="equal" fills it.
        ax_full = fig.add_axes(self._rect(4.78, _ROW_BOTTOM, _ROW_HEIGHT, _ROW_HEIGHT))
        colorbar_axis = fig.add_axes(
            self._rect(4.78 + _ROW_HEIGHT + 0.08, _ROW_BOTTOM, 0.11, _ROW_HEIGHT)
        )
        return ax_full, colorbar_axis

    def _add_difficulty_axes(self, fig: Figure) -> list[Axes]:
        # The SNR titles sit near y = 3.28 in, more than an inch below the
        # "Predicted regime" label of panel (b).
        axes: list[Axes] = []
        previous: Axes | None = None
        for index in range(3):
            axis = fig.add_axes(
                self._rect(0.62 + index * 2.30, 1.28, 2.14, 1.92),
                sharey=previous,
            )
            axes.append(axis)
            previous = axis
        return axes

    def _draw_pca(self, axis: Axes, legend_axis: Axes) -> None:
        embedding = self.data.embedding
        pc1_var = 100.0 * self.data.explained[0]
        pc2_var = 100.0 * self.data.explained[1]
        self._draw_cloud(axis, embedding, point_size=12, point_alpha=0.40, centroid_size=40)
        axis.axhline(0.0, color="#d5d5d5", lw=0.5, zorder=1)
        axis.axvline(0.0, color="#d5d5d5", lw=0.5, zorder=1)
        axis.set_xlabel(f"PC1 ({pc1_var:.1f}% var.)", fontsize=8, color=_INK)
        axis.set_ylabel(f"PC2 ({pc2_var:.1f}% var.)", fontsize=8, color=_INK)
        axis.set_aspect("equal", adjustable="datalim")
        _style_axis(axis)
        axis.tick_params(labelsize=7)
        # The compass sits inside the existing frame. Restore the data
        # limits so its circle does not shift the equal-aspect window.
        data_limits = axis.dataLim.frozen()
        self._draw_loading_compass(axis)
        axis.dataLim.set(data_limits)
        axis.autoscale_view()
        self._draw_silhouette_box(axis)
        handles = [
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker=_regime_marker(regime),
                ms=4.6,
                mfc=REGIME_COLORS.get(regime, _INK),
                mec="white",
                mew=0.3,
                label=regime_label(regime),
            )
            for regime in REGIME_PUBLICATION_ORDER
        ]
        legend_axis.legend(
            handles=handles,
            loc="center",
            ncol=3,
            frameon=False,
            fontsize=6.2,
            handlelength=1.05,
            handletextpad=0.32,
            columnspacing=0.70,
            labelspacing=0.28,
            borderaxespad=0.0,
            labelcolor=_INK,
        )

    def _draw_cloud(
        self,
        axis: Axes,
        frame: pd.DataFrame,
        *,
        point_size: float,
        point_alpha: float,
        centroid_size: float,
    ) -> None:
        """Ellipses, shuffled points, then centroids, in that order."""
        present = [regime for regime in REGIME_PUBLICATION_ORDER if (frame["regime"] == regime).any()]
        for regime in present:
            block = frame.loc[frame["regime"] == regime]
            color = REGIME_COLORS.get(regime, _INK)
            _ellipse_95(
                axis,
                block["PC1"].to_numpy(dtype=float),
                block["PC2"].to_numpy(dtype=float),
                color,
                regime=regime,
            )
        _scatter_shuffled(axis, frame, size=point_size, alpha=point_alpha)
        _scatter_centroids(axis, frame, size=centroid_size)

    def _draw_silhouette_box(self, axis: Axes) -> None:
        """Quiet upper-left callout. That corner is empty on this cell."""
        value = f"{self.data.silhouette:.2f}"
        axis.text(
            0.025,
            0.975,
            f"Global Silhouette = {value}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.4,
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

    def _draw_loading_compass(self, axis: Axes) -> None:
        """Draw the four dominant loadings from a shifted origin.

        Directions are the PC1–PC2 loading vectors. The longest reaches
        ``_COMPASS_RADIUS`` and the other three keep their relative length.
        Labels sit just past each tip. Proximity and Similarity are 13°
        apart, so their labels leave the ray on opposite sides.
        """
        names = select_dominant_loadings(self.data.loadings)
        vectors = np.array(
            [
                [
                    float(self.data.loadings.at[name, "PC1"]),
                    float(self.data.loadings.at[name, "PC2"]),
                ]
                for name in names
            ],
            dtype=float,
        )
        lengths = np.linalg.norm(vectors, axis=1)
        longest = float(np.max(lengths))
        origin = _COMPASS_ORIGIN
        axis.add_patch(
            Circle(
                (float(origin[0]), float(origin[1])),
                _COMPASS_RADIUS * 0.62,
                fill=False,
                edgecolor="#c5c5c5",
                linewidth=0.6,
                alpha=0.25,
                zorder=4,
            )
        )
        axis.plot(
            [float(origin[0])],
            [float(origin[1])],
            linestyle="none",
            marker="o",
            ms=2.1,
            color="#8a8a8a",
            zorder=5,
        )
        # Nudges are in PC units from a point just past the tip.
        # Visibility hangs under its shaft. Similarity drops below its tip,
        # clear of the fBm ellipse. Proximity sits above that pair.
        nudges = {
            "visibility": (np.array([0.18, -0.10]), "left", "top"),
            "proximity": (np.array([0.00, 0.12]), "center", "bottom"),
            "similarity": (np.array([0.22, -0.55]), "left", "top"),
            "transition": (np.array([0.32, -0.02]), "right", "center"),
        }
        for name, vector, length in zip(names, vectors, lengths, strict=True):
            family = name.split("__", 1)[0]
            color = _view_color(family)
            unit = vector / float(length)
            tip = origin + unit * (_COMPASS_RADIUS * float(length) / longest)
            nudge, ha, va = nudges[family]
            label_at = tip + 0.10 * unit + nudge
            axis.annotate(
                "",
                xy=(float(tip[0]), float(tip[1])),
                xytext=(float(origin[0]), float(origin[1])),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 1.05,
                    "mutation_scale": 8,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=5,
            )
            axis.text(
                float(label_at[0]),
                float(label_at[1]),
                feature_axis_label(name),
                color=color,
                fontsize=6.0,
                ha=ha,
                va=va,
                fontfamily=_FONT,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
                zorder=6,
                clip_on=False,
            )
        axis.text(
            float(origin[0]),
            float(origin[1] + _COMPASS_RADIUS + 1.55),
            "PC loadings",
            color="#8a8a8a",
            fontsize=5.6,
            ha="center",
            va="bottom",
            fontfamily=_FONT,
            zorder=6,
            clip_on=False,
        )
        logger.info("Dominant loadings: %s", ", ".join(names))

    def _draw_confusion(self, full_axis: Axes, colorbar_axis: Axes) -> None:
        labels = [
            f"{index}. {regime_label(regime)}"
            for index, regime in enumerate(REGIME_PUBLICATION_ORDER, start=1)
        ]
        image = _heatmap(
            full_axis,
            self.data.confusion["full"],
            annotate=True,
            fontsize=5.6,
        )
        full_axis.set_xticks(range(len(labels)))
        full_axis.set_xticklabels(
            [str(index) for index in range(1, len(labels) + 1)],
            fontsize=6.0,
        )
        full_axis.set_yticks(range(len(labels)))
        full_axis.set_yticklabels(labels, fontsize=6.0)
        full_axis.set_xlabel("Predicted regime", fontsize=7.4, color=_INK)
        full_axis.set_ylabel("True regime", fontsize=7.5, color=_INK)
        full_axis.tick_params(length=0, pad=1.5, colors=_INK)
        _matrix_title(full_axis, "Full · RF", _FULL, fontsize=7.2)
        bar = full_axis.figure.colorbar(image, cax=colorbar_axis)
        bar.set_ticks([0, 20, 40, 60, 80, 100])
        bar.set_label("Recall (%)", fontsize=7, color=_INK, labelpad=4)
        bar.ax.yaxis.label.set_clip_on(False)
        bar.ax.tick_params(labelsize=6, colors=_INK, width=0.4, length=2)
        bar.outline.set_linewidth(0.4)
        for spine in full_axis.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.5)

    def _draw_difficulty(self, axes: list[Axes]) -> None:
        curve = self.data.curve
        y_low = float(np.nanmin(curve["macro_f1_ci_low"]))
        y_high = float(np.nanmax(curve["macro_f1_ci_high"]))
        for axis, token in zip(axes, _SNR_ORDER):
            block = curve[curve["snr"] == token]
            for view in _VIEWS:
                color = _view_color(view)
                rf = block[
                    (block["view"] == view) & (block["model"] == "random_forest")
                ].sort_values("n_steps")
                if rf.empty:
                    continue
                x = rf["n_steps"].to_numpy(dtype=float)
                y = rf["macro_f1_oof"].to_numpy(dtype=float)
                axis.fill_between(
                    x,
                    rf["macro_f1_ci_low"].to_numpy(dtype=float),
                    rf["macro_f1_ci_high"].to_numpy(dtype=float),
                    color=color,
                    alpha=0.16,
                    linewidth=0,
                    zorder=1,
                )
                axis.plot(
                    x,
                    y,
                    color=color,
                    lw=1.7 if view == "full" else 1.15,
                    marker="o",
                    ms=3.2,
                    zorder=3 if view == "full" else 2,
                )
            axis.set_xticks(list(_LENGTH_TICKS))
            axis.set_xticklabels([str(n) for n in _LENGTH_TICKS], fontsize=6.4)
            axis.set_xlim(160, 1640)
            _style_axis(axis)
            axis.yaxis.grid(True, lw=0.35, color="#e4e4e4", zorder=0)
            axis.set_axisbelow(True)
            axis.text(
                0.5,
                1.045,
                _snr_label(token),
                transform=axis.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=_INK,
                fontfamily=_FONT,
                clip_on=False,
            )
        self._mark_operating_points(axes[1])
        axes[0].set_ylabel("Macro-F1", fontsize=8, color=_INK)
        axes[0].set_ylim(max(0.18, y_low - 0.04), min(1.05, y_high + 0.035))
        axes[0].set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        for axis in axes[1:]:
            axis.tick_params(labelleft=False)
        for axis in axes:
            axis.tick_params(axis="y", labelsize=7)
            axis.set_xlabel(r"Series length $N$", fontsize=7.5, color=_INK)
        handles = [
            Line2D([0], [0], color=_view_color(view), lw=1.6, label=_view_name(view))
            for view in _VIEWS
        ]
        handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    linestyle="none",
                    marker="o",
                    ms=5.5,
                    mfc="white",
                    mec=_REFERENCE,
                    mew=1.0,
                    label="Reference",
                ),
                Line2D(
                    [0],
                    [0],
                    linestyle="none",
                    marker="*",
                    ms=8,
                    mfc=_INK,
                    mec=_INK,
                    label="Primary cell",
                ),
            ]
        )
        axes[0].figure.legend(
            handles=handles,
            loc="lower center",
            ncol=7,
            frameon=False,
            fontsize=6.3,
            bbox_to_anchor=(0.50, 0.004),
            handlelength=1.35,
            handletextpad=0.32,
            columnspacing=0.85,
            borderaxespad=0.0,
        )

    def _mark_operating_points(self, axis: Axes) -> None:
        curve = self.data.curve
        block = curve[
            (curve["snr"] == "20")
            & (curve["view"] == "full")
            & (curve["model"] == "random_forest")
        ]
        for n_steps, label, marker, face, edge, size, text_offset, align in (
            # Reference sits directly above its marker so the arrow is vertical
            # and stays off the curves. Primary cell stays left of the star.
            (500, "Reference", "o", "white", _REFERENCE, 52, (0, 14), "center"),
            (1500, "Primary cell", "*", _INK, _INK, 96, (-12, 11), "right"),
        ):
            hit = block[block["n_steps"] == n_steps]
            if hit.empty:
                raise ValueError(f"Difficulty curve missing full RF at N={n_steps}, 20 dB")
            y = float(hit.iloc[0]["macro_f1_oof"])
            axis.scatter(
                [n_steps],
                [y],
                marker=marker,
                s=size,
                facecolors=face,
                edgecolors=edge,
                linewidths=0.9,
                zorder=6,
            )
            annotate_kwargs: dict[str, object] = {
                "xy": (n_steps, y),
                "xytext": text_offset,
                "textcoords": "offset points",
                "ha": align,
                "va": "bottom",
                "fontsize": 6.0,
                "color": _INK,
                "fontfamily": _FONT,
                "zorder": 7,
                "clip_on": True,
            }
            if label == "Reference":
                # Short arrow through the empty band above the curves.
                annotate_kwargs["arrowprops"] = {
                    "arrowstyle": "-|>",
                    "color": _INK,
                    "lw": 0.55,
                    "shrinkA": 0,
                    "shrinkB": 3,
                    "mutation_scale": 6,
                }
            axis.annotate(label, **annotate_kwargs)

    def _add_panel_letters(
        self,
        fig: Figure,
        ax_pca: Axes,
        ax_full: Axes,
        ax_difficulty: Axes,
    ) -> None:
        # (a) and (b) share the top of the upper row. (b) sits the same
        # distance left of the matrix as (a) sits left of the PCA.
        # (a) and (c) share the left-margin x.
        top = ax_pca.get_position().y1
        offset = ax_pca.get_position().x0 - _PANEL_X
        letters = (
            ("(a)", _PANEL_X, top + 0.004),
            ("(b)", ax_full.get_position().x0 - offset, top + 0.004),
            ("(c)", _PANEL_X, ax_difficulty.get_position().y1 + 0.028),
        )
        for letter, x_pos, y_pos in letters:
            fig.text(
                x_pos,
                y_pos,
                letter,
                fontsize=11,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=_INK,
                fontfamily=_FONT,
            )


@dataclass(frozen=True)
class FigureS8Style:
    """Canvas for the four single-family confusion matrices.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches before ``bbox_inches='tight'``.
    pad_inches
        Outer padding passed to ``savefig``.
    dpi
        Raster resolution of the heatmaps.
    """

    width_in: float = 7.84
    height_in: float = 7.20
    pad_inches: float = 0.06
    dpi: int = 300


class ManuscriptFigureS8:
    """Supplementary 2×2 of row-normalized single-family confusion matrices."""

    def __init__(
        self,
        data: Figure2Data,
        style: FigureS8Style | None = None,
    ) -> None:
        self.data = data
        self.style = style or FigureS8Style()
        self.last_validation: dict[str, object] | None = None

    def validate(self) -> dict[str, object]:
        """Check family OOF matrices against Section 4.1 / Fig. S3 / Table 4."""
        metrics_path = _require(_METRICS)
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = payload["config"]
        assert int(config["n_steps"]) == 1500
        assert int(config["n_realizations"]) == 20
        assert int(config["n_folds"]) == 5
        assert int(config["seed"]) == 42
        macro_f1 = {
            str(view_payload["view"]): float(view_payload["macro_f1_mean"])
            for view_payload in payload["classification"]["views"]
            if view_payload["model"] == "random_forest"
            and view_payload["view"] in FAMILY_PUBLICATION_ORDER
        }
        summary = validate_figure_s8(
            self.data.confusion,
            critical_pair_details=payload["classification"]["critical_pair_details"],
            macro_f1=macro_f1,
        )
        self.last_validation = summary
        return summary

    def build(self) -> Figure:
        """Return the four family matrices with one shared colorbar.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        summary = self.validate()
        logger.info(
            "Figure S8 validation OK: Macro-F1=%s; mutual points=%s; "
            "sim mutual=%.1f%%; transition regime recall=%.0f%%",
            summary["macro_f1_vs_table4"],
            summary["mutual_family_pair_points"],
            summary["anchors"]["similarity_fbm_brownian"]["mutual_mean_pct"],  # type: ignore[index]
            summary["anchors"]["transition"]["regime_switching_recall_pct"],  # type: ignore[index]
        )
        style = self.style
        _apply_font()
        fig = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        axes, colorbar_axis = self._add_axes(fig)
        image = None
        for axis, view in zip(axes, FAMILY_PUBLICATION_ORDER):
            image = _heatmap(
                axis,
                self.data.confusion[view],
                annotate=True,
                fontsize=6.6,
                text_color=_text_on_blues_wcag,
                draw_grid=True,
                grid_color="#e6ebf0",
                grid_linewidth=0.45,
            )
            self._decorate(axis, view)
        if image is None:
            raise RuntimeError("Figure S8 did not draw a confusion matrix")
        bar = fig.colorbar(image, cax=colorbar_axis)
        bar.set_ticks([0, 20, 40, 60, 80, 100])
        bar.set_label("Recall (%)", fontsize=8, color=_INK)
        bar.ax.tick_params(labelsize=7, colors=_INK, width=0.4, length=2)
        bar.outline.set_linewidth(0.4)
        fig.canvas.draw()
        for axis in fig.axes:
            _keep_ticks_inside(axis, which="both")
        self._add_panel_letters(fig, axes)
        logger.info(
            "Built Figure S8 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write ``paper/latex/figures/Figure_S8.pdf`` and close the figure."""
        figure = self.build()
        return _save_figure(
            figure,
            path,
            pad_inches=self.style.pad_inches,
            dpi=self.style.dpi,
        )

    def _rect(self, x_in: float, y_in: float, w_in: float, h_in: float) -> tuple[float, float, float, float]:
        style = self.style
        return (
            x_in / style.width_in,
            y_in / style.height_in,
            w_in / style.width_in,
            h_in / style.height_in,
        )

    def _add_axes(self, fig: Figure) -> tuple[list[Axes], Axes]:
        # Order matches Table 2: Visibility, Proximity, Transition, Similarity
        # as top-left, top-right, bottom-left, bottom-right.
        cell = 2.55
        x_left = 1.42
        x_right = 4.28
        y_bottom = 0.64
        y_top = 3.74
        origins = (
            (x_left, y_top),
            (x_right, y_top),
            (x_left, y_bottom),
            (x_right, y_bottom),
        )
        axes = [fig.add_axes(self._rect(x, y, cell, cell)) for x, y in origins]
        colorbar_axis = fig.add_axes(self._rect(7.00, y_bottom, 0.14, y_top + cell - y_bottom))
        return axes, colorbar_axis

    def _decorate(self, axis: Axes, view: str) -> None:
        names = [
            f"{index}. {regime_label(regime)}"
            for index, regime in enumerate(REGIME_PUBLICATION_ORDER, start=1)
        ]
        numbers = [str(index) for index in range(1, len(names) + 1)]
        column = 0 if view in {"visibility", "transition"} else 1
        row = 1 if view in {"visibility", "proximity"} else 0
        axis.set_xticks(range(len(numbers)))
        axis.set_yticks(range(len(names)))
        if row == 0:
            axis.set_xticklabels(numbers, fontsize=7.0)
            axis.set_xlabel("Predicted regime", fontsize=8, color=_INK)
        else:
            axis.set_xticklabels([])
        if column == 0:
            axis.set_yticklabels(names, fontsize=6.5)
            axis.set_ylabel("True regime", fontsize=8, color=_INK)
        else:
            axis.set_yticklabels([])
        # Discrete ticks on every panel; labels only on outer edges.
        axis.tick_params(
            which="major",
            length=2.2,
            width=0.45,
            pad=1.5,
            colors=_INK,
            bottom=True,
            top=False,
            left=True,
            right=False,
            labelbottom=row == 0,
            labelleft=column == 0,
        )
        _matrix_title(axis, f"{_view_name(view)} · RF", _view_color(view), fontsize=8.5)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.5)
            spine.set_zorder(5)

    def _add_panel_letters(self, fig: Figure, axes: list[Axes]) -> None:
        left_x = axes[0].get_position().x0 - 0.018
        right_x = axes[1].get_position().x0 - 0.018
        top_y = axes[0].get_position().y1 + 0.012
        bottom_y = axes[2].get_position().y1 + 0.012
        for letter, x_pos, y_pos in (
            ("(a)", left_x, top_y),
            ("(b)", right_x, top_y),
            ("(c)", left_x, bottom_y),
            ("(d)", right_x, bottom_y),
        ):
            fig.text(
                x_pos,
                y_pos,
                letter,
                fontsize=11,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=_INK,
                fontfamily=_FONT,
            )
