"""Supplementary Figure S5: four-class surrogate-type classification.

Panel (a) is fold-mean Macro-F1 for random forest and L2 logistic
regression on the five sanitized views. Panel (b) is the row-normalized
out-of-fold confusion of the random forest. Scores are the stored
five-fold means and standard deviations in ``b2_surr_multiclass_f1.csv``
(population standard deviation across folds, not a bootstrap interval).
The confusion counts are the pooled out-of-fold predictions from the same
split, refit on ``features_clean.npz`` and checked against those means
before being written to ``b2_surr_multiclass_confusion_rf.csv``.

The canvas width is the ``cas-sc`` text width. There is no in-figure title.
Family colors are the Fig. S7 palette; logistic bars use the Fig. 5(b)
white face, colored edge, and hatch. The Visibility mask is every sanitized
column with that prefix, including the dHVG descriptors the RQ3 cache
assigns to Visibility.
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
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.base import clone

from tsg.audit.artifacts import load_features_npz
from tsg.audit.classification import ViewMetrics, _evaluate_view, _make_models
from tsg.audit.config import AuditConfig
from tsg.audit.plotting import FAMILY_COLORS
from tsg.audit.publication_labels import FAMILY_PUBLICATION_ORDER, family_label
from tsg.audit.surrogates import _view_specs

logger = logging.getLogger(__name__)

_INK = "#222222"
_MUTED = "#6a6a6a"
_FULL = "#222222"
_GRID = "#d5d5d5"
_FONT = "DejaVu Sans"
_RF = "random_forest"
_LR = "logistic"
_MODELS: tuple[str, ...] = (_RF, _LR)
_VIEWS: tuple[str, ...] = (*FAMILY_PUBLICATION_ORDER, "full")
_CLASSES: tuple[str, ...] = ("original", "shuffled", "ft", "iaaft")
_CLASS_TICKS: tuple[str, ...] = ("Orig.", "Shuf.", "FT", "IAAFT")
_CHANCE = 0.25
_N_PER_CLASS = 140
# Smallest type that stays at least 7 pt after ``width=\\textwidth`` scaling
# of a tight bounding box a few percent wider than the text block.
_MIN_FONT = 7.4

_SCORE_COLUMNS: tuple[str, ...] = (
    "family",
    "model",
    "macro_f1_mean",
    "macro_f1_std",
)
_CONFUSION_COLUMNS: tuple[str, ...] = (
    "view",
    "true_class",
    "predicted_class",
    "count",
    "recall",
)


@dataclass(frozen=True)
class FigureS5Style:
    """Column geometry for the ``cas-sc`` text width.

    Attributes
    ----------
    width_in, height_in
        Canvas size in inches. ``width_in`` is 164.6 mm, the class text
        width used by the other single-column figures.
    pad_inches
        Outer padding passed to ``savefig(..., bbox_inches="tight")``.
    dpi
        Raster resolution of the confusion heatmaps. Text and rules stay
        vector.
    """

    width_in: float = 6.48
    height_in: float = 5.72
    # Extra pad keeps the left panel letters and the bottom "Predicted class"
    # label inside the tight MediaBox after savefig (glyph bearings can
    # otherwise sit slightly outside the reported text extents).
    pad_inches: float = 0.14
    dpi: int = 300


@dataclass(frozen=True)
class MacroF1Score:
    """One stored fold-mean Macro-F1.

    Attributes
    ----------
    view
        ``visibility``, ``proximity``, ``transition``, ``similarity``, or
        ``full``.
    model
        ``random_forest`` or ``logistic``.
    mean
        Mean of the five stratified-fold Macro-F1 scores.
    std
        Population standard deviation of those five scores (``ddof=0``),
        as stored. This is not a standard error and not a bootstrap
        interval.
    """

    view: str
    model: str
    mean: float
    std: float


@dataclass(frozen=True)
class FigureS5Data:
    """Cached inputs for supplementary Figure S5.

    Attributes
    ----------
    scores
        Ten fold-mean rows, five views by two classifiers.
    confusion
        Random-forest recall matrices in ``_CLASSES`` order. Each row sums
        to 1 and each row of the companion counts sums to 140.
    counts
        Integer out-of-fold counts in the same order as ``confusion``.
    """

    scores: tuple[MacroF1Score, ...]
    confusion: dict[str, pd.DataFrame]
    counts: dict[str, pd.DataFrame]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_tables_dir() -> Path:
    """Return the N=1500 / SNR=20 dB paper-bundle table directory."""
    return _repo_root() / "outputs" / "n1500_snr20_bundle" / "paper_bundle" / "tables"


def default_features_path() -> Path:
    """Return the sanitized RQ3 feature matrix."""
    return (
        _repo_root()
        / "outputs"
        / "n1500_snr20_bundle"
        / "reports"
        / "phase2_surrogates"
        / "data"
        / "features_clean.npz"
    )


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Figure S5 cache is missing: {path}")
    return path


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source.name} is missing columns {missing}")


def _view_color(view: str) -> str:
    if view == "full":
        return _FULL
    return FAMILY_COLORS[view]


def _view_name(view: str) -> str:
    if view == "full":
        return "Full"
    return family_label(view)


def _three_decimals(value: float) -> str:
    """Format ``value`` to three decimals with half-up rounding."""
    quantized = Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{quantized:.3f}"


def _matrix(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    pivot = frame.pivot(index="true_class", columns="predicted_class", values=value)
    ordered = pivot.reindex(index=list(_CLASSES), columns=list(_CLASSES))
    if ordered.isna().any().any():
        raise ValueError("Confusion table is missing a class pair")
    return ordered


def _validate_confusion(view: str, counts: pd.DataFrame, recall: pd.DataFrame) -> None:
    count_values = counts.to_numpy(dtype=float)
    recall_values = recall.to_numpy(dtype=float)
    row_counts = count_values.sum(axis=1)
    if not np.allclose(row_counts, _N_PER_CLASS):
        raise ValueError(f"{view} confusion rows do not sum to {_N_PER_CLASS} counts")
    if not np.allclose(recall_values.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError(f"{view} recall rows do not sum to 1")
    expected = count_values / _N_PER_CLASS
    if not np.allclose(recall_values, expected, atol=1e-12):
        raise ValueError(f"{view} recall is not count / {_N_PER_CLASS}")


def load_figure_s5_data(tables_dir: Path | None = None) -> FigureS5Data:
    """Load the stored four-class scores and the RF confusion counts.

    Parameters
    ----------
    tables_dir
        Directory that holds ``b2_surr_multiclass_f1.csv`` and
        ``b2_surr_multiclass_confusion_rf.csv``. Defaults to the evaluation-cell
        paper bundle.

    Returns
    -------
    FigureS5Data
        Scores and row-normalized confusion in publication order.

    Raises
    ------
    FileNotFoundError
        If either table is absent.
    ValueError
        If a view, model, or class is missing, or a confusion row is not
        a 140-count distribution.
    """
    directory = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    score_path = _require(directory / "b2_surr_multiclass_f1.csv")
    confusion_path = _require(directory / "b2_surr_multiclass_confusion_rf.csv")
    scores_frame = pd.read_csv(score_path)
    confusion_frame = pd.read_csv(confusion_path)
    _require_columns(scores_frame, _SCORE_COLUMNS, score_path)
    _require_columns(confusion_frame, _CONFUSION_COLUMNS, confusion_path)

    scores: list[MacroF1Score] = []
    for view in _VIEWS:
        for model in _MODELS:
            match = scores_frame[
                (scores_frame["family"] == view) & (scores_frame["model"] == model)
            ]
            if len(match) != 1:
                raise ValueError(f"Expected one Macro-F1 row for {view} / {model}")
            row = match.iloc[0]
            mean = float(row["macro_f1_mean"])
            std = float(row["macro_f1_std"])
            if not np.isfinite(mean) or not np.isfinite(std) or std < 0.0:
                raise ValueError(f"Non-finite Macro-F1 dispersion for {view} / {model}")
            scores.append(MacroF1Score(view=view, model=model, mean=mean, std=std))

    confusion: dict[str, pd.DataFrame] = {}
    counts: dict[str, pd.DataFrame] = {}
    for view in _VIEWS:
        block = confusion_frame[confusion_frame["view"] == view]
        if len(block) != len(_CLASSES) ** 2:
            raise ValueError(f"{view} confusion does not have 16 class pairs")
        count_matrix = _matrix(block, "count")
        recall_matrix = _matrix(block, "recall")
        _validate_confusion(view, count_matrix, recall_matrix)
        counts[view] = count_matrix.astype(int)
        confusion[view] = recall_matrix.astype(float)

    logger.info(
        "Loaded Figure S5 cache: %d scores, %d confusion views",
        len(scores),
        len(confusion),
    )
    return FigureS5Data(scores=tuple(scores), confusion=confusion, counts=counts)


def refit_cached_four_class(features_path: Path | None = None) -> dict[str, dict[str, ViewMetrics]]:
    """Refit the four-class task on the sanitized RQ3 feature cache.

    Uses the same stratified 5-fold splitter (seed 42), the same model
    definitions, and the same family masks as the audit that wrote
    ``b2_surr_multiclass_f1.csv``. The sanitized matrix is not cleaned
    again. Graphs are not rebuilt.

    Parameters
    ----------
    features_path
        ``features_clean.npz`` from the RQ3 report. Defaults to the
        evaluation-cell cache.

    Returns
    -------
    dict
        ``view -> model -> ViewMetrics``, including fold-mean Macro-F1 and
        the pooled out-of-fold confusion.
    """
    path = _require(Path(features_path) if features_path is not None else default_features_path())
    stored = load_features_npz(path)
    features = pd.DataFrame(stored["X"], columns=stored["feature_names"])
    labels = pd.Series(stored["transform_or_kind"], name="surrogate_kind")
    if sorted(labels.unique()) != sorted(_CLASSES):
        raise ValueError("Feature cache surrogate labels are not the four-class task")
    audit = AuditConfig(seed=42, n_folds=5, regimes=_CLASSES)
    models = _make_models(audit.seed)
    fitted: dict[str, dict[str, ViewMetrics]] = {}
    for view_name, mask in _view_specs(list(features.columns)):
        view_features = features.loc[:, mask]
        fitted[view_name] = {}
        for model_name, model in models.items():
            fitted[view_name][model_name] = _evaluate_view(
                view_features,
                labels,
                view=view_name,
                model_name=model_name,
                model=clone(model),
                config=audit,
            )
    return fitted


def _score(data: FigureS5Data, view: str, model: str) -> MacroF1Score:
    matches = [row for row in data.scores if row.view == view and row.model == model]
    if len(matches) != 1:
        raise KeyError(f"No Macro-F1 score for {view} / {model}")
    return matches[0]


def _text_on_blues(percent: float) -> str:
    """Black or white digits on the Blues scale, ``percent`` in 0–100."""
    rgba = plt.get_cmap("Blues")(float(np.clip(percent, 0.0, 100.0)) / 100.0)
    luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return "white" if luminance < 0.55 else _INK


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
    plt.rcParams["hatch.linewidth"] = 0.55


class ManuscriptFigureS5:
    """Two-panel four-class surrogate figure for the supplement."""

    def __init__(
        self,
        data: FigureS5Data | None = None,
        style: FigureS5Style | None = None,
    ) -> None:
        self.data = data if data is not None else load_figure_s5_data()
        self.style = style or FigureS5Style()

    def build(self) -> Figure:
        """Return the figure with no global title.

        Returns
        -------
        matplotlib.figure.Figure
            Open figure. The caller saves and closes it.
        """
        _apply_style()
        style = self.style
        fig = plt.figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        fig.patch.set_facecolor("white")
        bar_axis, matrix_axes, colorbar_axis = self._add_axes(fig)
        self._draw_bars(bar_axis)
        image = None
        for axis, view in zip(matrix_axes, _VIEWS, strict=True):
            image = self._draw_matrix(axis, view, annotate_rows=(view == _VIEWS[0]))
        if image is None:
            raise RuntimeError("Figure S5 did not draw a confusion matrix")
        self._draw_colorbar(fig, image, colorbar_axis)
        self._shared_matrix_labels(fig, matrix_axes)
        # Keep a few tenths of an inch clear of the left figure edge so the
        # opening parentheses survive the tight MediaBox.
        self._panel_letter(fig, 0.16, 5.46, "(a)")
        self._panel_letter(fig, 0.16, 2.58, "(b)")
        logger.info(
            "Built Figure S5 at %.2f x %.2f in",
            style.width_in,
            style.height_in,
        )
        return fig

    def save(self, path: Path) -> Path:
        """Write the PDF and close the figure.

        Parameters
        ----------
        path
            Destination, normally ``paper/latex/figures/Figure_S5.pdf``.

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

    def _rect(self, x_in: float, y_in: float, w_in: float, h_in: float) -> tuple[float, float, float, float]:
        style = self.style
        return (
            x_in / style.width_in,
            y_in / style.height_in,
            w_in / style.width_in,
            h_in / style.height_in,
        )

    def _add_axes(self, fig: Figure) -> tuple[Axes, list[Axes], Axes]:
        # Bar groups and confusion matrices share one horizontal pitch so
        # each matrix sits under its Macro-F1 pair.
        bar_left = 0.74
        bar_width = 4.95
        pitch = bar_width / len(_VIEWS)
        side = 0.86
        matrix_left0 = bar_left + (pitch - side) / 2.0
        bar_axis = fig.add_axes(self._rect(bar_left, 3.05, bar_width, 2.28))
        # Sit the matrices just under the panel-(a) family labels.
        matrix_bottom = 1.70
        matrix_axes = [
            fig.add_axes(
                self._rect(matrix_left0 + index * pitch, matrix_bottom, side, side)
            )
            for index in range(len(_VIEWS))
        ]
        last_right = matrix_left0 + (len(_VIEWS) - 1) * pitch + side
        colorbar_axis = fig.add_axes(self._rect(last_right + 0.10, matrix_bottom, 0.13, side))
        return bar_axis, matrix_axes, colorbar_axis

    def _draw_bars(self, axis: Axes) -> None:
        x = np.arange(len(_VIEWS), dtype=float)
        width = 0.36
        for model in _MODELS:
            rows = [_score(self.data, view, model) for view in _VIEWS]
            values = np.array([row.mean for row in rows], dtype=float)
            std = np.array([row.std for row in rows], dtype=float)
            offset = -width / 2.0 if model == _RF else width / 2.0
            colors = [_view_color(view) for view in _VIEWS]
            centers = x + offset
            if model == _RF:
                axis.bar(
                    centers,
                    values,
                    width=width * 0.92,
                    color=colors,
                    edgecolor=colors,
                    linewidth=0.4,
                    zorder=3,
                    label="RF",
                )
            else:
                axis.bar(
                    centers,
                    values,
                    width=width * 0.92,
                    facecolor="white",
                    edgecolor=colors,
                    hatch="///",
                    linewidth=0.8,
                    zorder=3,
                    label="LR",
                )
            axis.errorbar(
                centers,
                values,
                yerr=std,
                fmt="none",
                ecolor=_INK,
                elinewidth=0.6,
                capsize=2.0,
                capthick=0.6,
                zorder=4,
            )
            for center, value, spread in zip(centers, values, std, strict=True):
                axis.text(
                    center,
                    value + spread + 0.028,
                    _three_decimals(float(value)),
                    ha="center",
                    va="bottom",
                    fontsize=_MIN_FONT,
                    color=_INK,
                    fontfamily=_FONT,
                    zorder=5,
                    clip_on=False,
                )
        axis.axhline(
            _CHANCE,
            color=_MUTED,
            linestyle=(0, (3.2, 1.6)),
            linewidth=0.8,
            zorder=2,
        )
        axis.set_xlim(-0.55, len(_VIEWS) - 0.45)
        axis.set_ylim(0.0, 1.0)
        axis.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        axis.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
        axis.set_ylabel("Macro-F1", fontsize=8.0, color=_INK, labelpad=3)
        axis.set_xticks(x)
        axis.set_xticklabels([_view_name(view) for view in _VIEWS], fontsize=7.5)
        for tick, view in zip(axis.get_xticklabels(), _VIEWS, strict=True):
            tick.set_color(_view_color(view))
            tick.set_fontname(_FONT)
        axis.yaxis.grid(True, linestyle=":", color=_GRID, linewidth=0.5, zorder=0)
        axis.set_axisbelow(True)
        self._despine(axis)
        axis.tick_params(axis="y", labelsize=7.5, length=2.6, width=0.5, colors=_INK)
        axis.tick_params(axis="x", length=0, pad=2)
        legend = axis.legend(
            handles=[
                Patch(facecolor="#777777", edgecolor="#777777", label="RF"),
                Patch(facecolor="white", edgecolor=_INK, hatch="///", label="LR"),
                Line2D(
                    [0],
                    [0],
                    color=_MUTED,
                    linestyle=(0, (3.2, 1.6)),
                    linewidth=0.9,
                    label="chance = 0.25",
                ),
            ],
            frameon=False,
            fontsize=7.4,
            loc="upper center",
            bbox_to_anchor=(0.50, 1.005),
            borderaxespad=0.0,
            ncol=3,
            handlelength=1.6,
            columnspacing=1.0,
        )
        for text in legend.get_texts():
            text.set_color(_INK)
            text.set_fontname(_FONT)

    def _draw_matrix(self, axis: Axes, view: str, *, annotate_rows: bool) -> object:
        recall = self.data.confusion[view]
        percent = recall.to_numpy(dtype=float) * 100.0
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
        for row in range(percent.shape[0]):
            for col in range(percent.shape[1]):
                value = float(percent[row, col])
                shown = int(round(value))
                if shown <= 0:
                    continue
                axis.text(
                    col,
                    row,
                    f"{shown}",
                    ha="center",
                    va="center",
                    fontsize=_MIN_FONT,
                    color=_text_on_blues(value),
                    fontfamily=_FONT,
                    zorder=2,
                )
        axis.set_xlim(-0.5, percent.shape[1] - 0.5)
        axis.set_ylim(percent.shape[0] - 0.5, -0.5)
        axis.set_xticks(range(len(_CLASS_TICKS)))
        axis.set_yticks(range(len(_CLASS_TICKS)))
        axis.set_xticklabels(_CLASS_TICKS, fontsize=7.4, rotation=90, ha="center", va="top")
        if annotate_rows:
            axis.set_yticklabels(_CLASS_TICKS, fontsize=7.4)
        else:
            axis.set_yticklabels([])
        for tick in axis.get_xticklabels():
            tick.set_fontname(_FONT)
            tick.set_color(_INK)
        for tick in axis.get_yticklabels():
            tick.set_fontname(_FONT)
            tick.set_color(_INK)
        axis.tick_params(axis="x", length=0, pad=1.0, colors=_INK)
        axis.tick_params(axis="y", length=0, pad=4.0, colors=_INK)
        axis.text(
            0.5,
            1.05,
            _view_name(view),
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=_view_color(view),
            fontfamily=_FONT,
            clip_on=False,
        )
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(_INK)
            spine.set_linewidth(0.45)
        return image

    def _draw_colorbar(self, fig: Figure, image: object, axis: Axes) -> None:
        bar = fig.colorbar(image, cax=axis)
        bar.set_ticks([0, 20, 40, 60, 80, 100])
        bar.set_label("Recall (%)", fontsize=7.5, color=_INK, labelpad=3)
        bar.ax.tick_params(labelsize=7.4, colors=_INK, width=0.4, length=2)
        bar.outline.set_linewidth(0.4)
        bar.outline.set_edgecolor(_INK)
        for tick in bar.ax.get_yticklabels():
            tick.set_fontname(_FONT)

    def _shared_matrix_labels(self, fig: Figure, axes: list[Axes]) -> None:
        left = axes[0].get_position()
        right = axes[-1].get_position()
        fig.text(
            left.x0 - 0.085,
            0.5 * (left.y0 + left.y1),
            "True class",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.0,
            color=_INK,
            fontfamily=_FONT,
        )
        # 90-degree class ticks hang about 0.32 in below the matrices; leave
        # a little more room so the descenders of "Predicted class" stay
        # inside the tight MediaBox.
        fig.text(
            0.5 * (left.x0 + right.x1),
            left.y0 - 0.48 / self.style.height_in,
            "Predicted class",
            ha="center",
            va="top",
            fontsize=8.0,
            color=_INK,
            fontfamily=_FONT,
        )

    def _panel_letter(self, fig: Figure, x_in: float, y_in: float, letter: str) -> None:
        fig.text(
            x_in / self.style.width_in,
            y_in / self.style.height_in,
            letter,
            fontsize=9.0,
            fontweight="bold",
            color=_INK,
            ha="left",
            va="bottom",
            fontfamily=_FONT,
            zorder=6,
        )

    def _despine(self, axis: Axes) -> None:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(_INK)
            axis.spines[side].set_linewidth(0.6)
