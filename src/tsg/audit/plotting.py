"""Mandatory Phase-1 audit figures (matplotlib, 300 dpi)."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.covariance import EmpiricalCovariance

from tsg.audit.artifacts import save_figure_trio
from tsg.audit.classification import ClassificationResult
from tsg.audit.config import AuditConfig
from tsg.audit.geometry import GeometryResult
from tsg.audit.i18n import t
from tsg.audit.information import DYNAMIC_GROUPS
from tsg.audit.publication_labels import (
    family_label,
    feature_blocks,
    method_label,
    ordered_feature_names,
    regime_label,
)

logger = logging.getLogger(__name__)

REGIME_COLORS = {
    "white_noise": "#4c78a8",
    "brownian": "#9ecae9",
    "sine": "#59a14f",
    "quasiperiodic": "#8cd17d",
    "lorenz": "#e15759",
    "logistic": "#ff9d9a",
    "fbm_antipersistent": "#1f4e79",
    "fbm_persistent": "#6baed6",
    "arma_correlated": "#f2cf5b",
    "rossler": "#b279a2",
    "henon": "#d62728",
    "logistic_weak": "#d4a373",
    "regime_switching": "#9d755d",
}

# Same macro-partition as B1 ``DYNAMIC_GROUPS`` (exhaustive over the 12-regime panel).
DYNAMIC_GROUP_COLORS: dict[str, str] = {
    "stochastic": "#4c78a8",
    "chaotic_flows": "#f28e2b",
    "discrete_maps": "#59a14f",
    "structured_other": "#e15759",
}
DYNAMIC_GROUP_ORDER: tuple[str, ...] = (
    "stochastic",
    "chaotic_flows",
    "discrete_maps",
    "structured_other",
)


def _save(fig: plt.Figure, path: Path, dpi: int) -> Path:
    """Save PDF + SVG + PNG; return the PNG path for HTML embedding."""
    stem = path.with_suffix("")
    written = save_figure_trio(fig, stem, dpi=dpi)
    png = next((p for p in written if p.suffix == ".png"), written[0])
    return png


def _text_color_from_rgba(rgba: tuple[float, ...] | list[float]) -> str:
    """Pick black/white cell text from perceived luminance of an RGBA tuple."""
    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.50 else "black"


def _confidence_ellipse(ax, x, y, color, n_std: float = 2.0) -> None:
    if len(x) < 3:
        return
    cov = EmpiricalCovariance().fit(np.column_stack([x, y])).covariance_
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=theta,
        edgecolor=color,
        facecolor=color,
        alpha=0.15,
        lw=1.2,
    )
    ax.add_patch(ellipse)


def _short_feature_label(name: str) -> str:
    """Compress ``family__method__descriptor`` for axis ticks."""
    parts = str(name).split("__")
    if len(parts) >= 3:
        return f"{parts[-1]} · {parts[1]}"
    return str(name)


def _family_of(name: str) -> str:
    return str(name).split("__", 1)[0]


FAMILY_COLORS = {
    "visibility": "#4c78a8",
    "transition": "#f28e2b",
    "proximity": "#59a14f",
    "similarity": "#b07aa1",
}


def _plot_loading_bars(ax: plt.Axes, loadings: pd.DataFrame, pc: str, title: str) -> None:
    """Signed horizontal bars of the top-|loading| features on one PC."""
    ranked = loadings.reindex(loadings[pc].abs().sort_values(ascending=False).index).head(8)
    ranked = ranked.iloc[::-1]  # largest |loading| at top after barh
    colors = [FAMILY_COLORS.get(_family_of(i), "#777") for i in ranked.index]
    labels = [_short_feature_label(i) for i in ranked.index]
    vals = ranked[pc].to_numpy(dtype=float)
    ax.barh(labels, vals, color=colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0.0, color="#444", lw=0.9)
    ax.set_xlabel(f"loading {pc}")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    xmax = float(np.nanmax(np.abs(vals))) if vals.size else 0.1
    ax.set_xlim(-1.15 * xmax, 1.15 * xmax)


def plot_pca_projection(
    geometry: GeometryResult,
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """PCA scatter + ranked PC loadings (best panel for interpretation)."""
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    emb = geometry.embedding
    var = geometry.explained_variance_ratio
    pc1_var = 100.0 * var[0] if len(var) > 0 else 0.0
    pc2_var = 100.0 * var[1] if len(var) > 1 else 0.0

    fig = plt.figure(figsize=(14.8, 7.0))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.2, 1.0],
        wspace=0.38,
        hspace=0.45,
        top=0.78,
        bottom=0.10,
        left=0.07,
        right=0.98,
    )

    ax_a = fig.add_subplot(gs[:, 0])
    for regime in config.regimes:
        mask = emb["regime"] == regime
        ax_a.scatter(
            emb.loc[mask, "PC1"],
            emb.loc[mask, "PC2"],
            s=28,
            alpha=0.85,
            label=regime,
            color=REGIME_COLORS.get(regime, "#333"),
        )
        _confidence_ellipse(
            ax_a,
            emb.loc[mask, "PC1"].to_numpy(),
            emb.loc[mask, "PC2"].to_numpy(),
            REGIME_COLORS.get(regime, "#333"),
        )
    ax_a.set_xlabel(f"PC1 ({pc1_var:.1f}% var.)")
    ax_a.set_ylabel(f"PC2 ({pc2_var:.1f}% var.)")
    ax_a.set_title(t("pca_panel_a", lang))
    ax_a.legend(fontsize=8, frameon=False, loc="best")

    loadings = geometry.loadings.copy()
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])
    _plot_loading_bars(
        ax_b1,
        loadings,
        "PC1",
        t("pca_panel_b1", lang, pc1_var=pc1_var),
    )
    _plot_loading_bars(
        ax_b2,
        loadings,
        "PC2",
        t("pca_panel_b2", lang, pc2_var=pc2_var),
    )
    legend_handles = [
        Patch(facecolor=c, edgecolor="none", label=fam)
        for fam, c in FAMILY_COLORS.items()
    ]
    # Horizontal family legend above the B panels — leave air vs B1 title.
    fig.legend(
        handles=legend_handles,
        title=t("pca_family_legend", lang),
        fontsize=8,
        title_fontsize=9,
        loc="lower center",
        bbox_to_anchor=(0.74, 0.88),
        ncol=4,
        frameon=False,
        borderaxespad=0.4,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.suptitle(t("pca_suptitle", lang), fontsize=11, y=0.98)
    return _save(fig, output_dir / "01_pca_projection.png", config.figure_dpi)


def plot_pca_projection_by_group(
    geometry: GeometryResult,
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """PCA scatter coloured by dynamic macro-group (stochastic / chaotic / …).

    Uses the same embedding as :func:`plot_pca_projection`. Face colour and
    ellipses follow :data:`DYNAMIC_GROUPS`.
    """
    emb = geometry.embedding
    var = geometry.explained_variance_ratio
    pc1_var = 100.0 * var[0] if len(var) > 0 else 0.0
    pc2_var = 100.0 * var[1] if len(var) > 1 else 0.0
    regime_to_group = {
        regime: group for group, members in DYNAMIC_GROUPS.items() for regime in members
    }

    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    for group in DYNAMIC_GROUP_ORDER:
        members = [r for r in config.regimes if regime_to_group.get(r) == group]
        if not members:
            continue
        mask = emb["regime"].isin(members)
        if not bool(mask.any()):
            continue
        color = DYNAMIC_GROUP_COLORS[group]
        ax.scatter(
            emb.loc[mask, "PC1"],
            emb.loc[mask, "PC2"],
            s=36,
            alpha=0.80,
            color=color,
            edgecolors="white",
            linewidths=0.35,
            label=t(f"pca_group_{group}", lang),
            zorder=3,
        )
        _confidence_ellipse(
            ax,
            emb.loc[mask, "PC1"].to_numpy(),
            emb.loc[mask, "PC2"].to_numpy(),
            color,
        )
    # Unassigned regimes (should not happen on the 12-regime panel).
    known = set(regime_to_group)
    other = emb.loc[~emb["regime"].isin(known)]
    if not other.empty:
        ax.scatter(
            other["PC1"],
            other["PC2"],
            s=36,
            alpha=0.7,
            color="#777777",
            label="other",
            zorder=2,
        )

    ax.set_xlabel(f"PC1 ({pc1_var:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({pc2_var:.1f}% var.)")
    ax.set_title(t("pca_by_group_title", lang))
    ax.legend(fontsize=9, frameon=False, loc="best")
    fig.suptitle(t("pca_by_group_suptitle", lang), fontsize=10, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return _save(fig, output_dir / "10_pca_projection_by_group.png", config.figure_dpi)


def plot_confusion_grid(
    classification: ClassificationResult,
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """Normalized confusion matrices for the five ablation views (RF)."""
    wanted = [
        ("visibility", "random_forest"),
        ("transition", "random_forest"),
        ("proximity", "random_forest"),
        ("similarity", "random_forest"),
        ("full", "random_forest"),
    ]
    n_labels = max(len(config.regimes), 1)
    # Scale cell annotations and tick labels with the number of regimes so a
    # 12-class panel stays readable without overlapping names.
    tick_fs = 7 if n_labels <= 8 else 5
    cell_fs = 7 if n_labels <= 8 else 5
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    axes_flat = axes.ravel()
    for ax, (view, model) in zip(axes_flat, wanted):
        metrics = next(
            (v for v in classification.views if v.view == view and v.model == model),
            None,
        )
        ax.set_title(f"{view} · {model}", fontsize=10)
        if metrics is None:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            continue
        cm = metrics.confusion_normalized
        im = ax.imshow(cm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(cm.columns)))
        ax.set_yticks(range(len(cm.index)))
        ax.set_xticklabels(cm.columns, rotation=45, ha="right", fontsize=tick_fs)
        ax.set_yticklabels(cm.index, fontsize=tick_fs)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{100 * cm.iloc[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=cell_fs,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    # Hide the unused 6th cell of the 2×3 grid.
    axes_flat[-1].set_visible(False)
    fig.suptitle(t("confusion_suptitle", lang), fontsize=12)
    fig.tight_layout()
    return _save(fig, output_dir / "02_confusion_matrices_grid.png", config.figure_dpi)


def regime_fingerprint_frame(
    records: list[dict],
    config: AuditConfig,
) -> pd.DataFrame:
    """Regime-mean z-scores on the sanitized active descriptors.

    Columns with a non-finite entry or with variance at or below
    ``config.variance_eps`` are removed by
    :func:`tsg.audit.health.diagnose_and_clean`, the same filter that
    leaves 105 active descriptors on the primary evaluation cell. Each
    retained column is then centered and scaled across regimes with the
    sample standard deviation (``ddof=1``). A column that is constant
    across regime means is stored as 0. Dropping a column does not change
    the z-score of any other column.

    Parameters
    ----------
    records
        Ensemble records with ``dataset_id`` and a descriptor ``matrix``.
    config
        Audit configuration (regimes, methods, variance threshold).

    Returns
    -------
    pandas.DataFrame
        Index is ``config.regimes``. Columns are the active descriptors in
        family, method, and Table 3 order.
    """
    from tsg.audit.features import matrix_to_feature_row
    from tsg.audit.health import diagnose_and_clean

    rows = []
    for rec in records:
        flat = matrix_to_feature_row(rec["matrix"], methods=config.methods)
        flat["dataset_id"] = rec["dataset_id"]
        rows.append(flat)
    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c != "dataset_id"]
    health = diagnose_and_clean(df[feature_cols], config)
    active = ordered_feature_names(health.x_clean.columns)
    means = df.groupby("dataset_id")[active].mean().reindex(list(config.regimes))
    z = (means - means.mean(axis=0)) / means.std(axis=0).replace(0, np.nan)
    z = z.fillna(0.0)
    logger.info(
        "Regime fingerprint: %d active descriptors of %d raw columns",
        len(active),
        len(feature_cols),
    )
    return z


def _render_regime_fingerprint(z: pd.DataFrame) -> plt.Figure:
    """Draw the publication fingerprint heatmap and return the figure.

    The internal title is omitted (it repeats the caption). Individual
    descriptor ticks are omitted: 105 labels do not stay readable at
    text width. Family brackets and method names replace them. The
    within-method order is the Table 3 catalog.
    """
    n_rows, n_cols = z.shape
    fig = plt.figure(figsize=(7.48, 4.62))
    grid = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=(0.42, 3.55, 0.36),
        width_ratios=(1.0, 0.042),
        hspace=0.06,
        wspace=0.035,
        left=0.20,
        right=0.97,
        top=0.98,
        bottom=0.03,
    )
    ax_family = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])
    ax_method = fig.add_subplot(grid[2, 0])
    cax = fig.add_subplot(grid[1, 1])

    image = ax.imshow(
        z.to_numpy(dtype=float),
        aspect="auto",
        cmap="RdBu_r",
        vmin=-2.0,
        vmax=2.0,
        interpolation="nearest",
    )
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([regime_label(name) for name in z.index], fontsize=8)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=3, colors="#222222")
    ax.set_xlim(-0.5, n_cols - 0.5)
    for spine in ax.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(0.6)
    ax.set_title("")

    blocks = feature_blocks(list(z.columns))
    boundaries = {block[3] for block in blocks[:-1]}
    family_ends = {
        block[3]
        for index, block in enumerate(blocks[:-1])
        if blocks[index + 1][0] != block[0]
    }
    for edge in boundaries:
        is_family = edge in family_ends
        ax.axvline(
            edge - 0.5,
            color="#1a1a1a" if is_family else "#5c5c5c",
            lw=1.7 if is_family else 0.55,
            zorder=3,
        )

    ax_family.set_xlim(ax.get_xlim())
    ax_family.set_ylim(0.0, 1.0)
    ax_family.axis("off")
    ax_method.set_xlim(ax.get_xlim())
    ax_method.set_ylim(0.0, 1.0)
    ax_method.axis("off")

    family_spans: list[tuple[str, int, int]] = []
    for family, _method, start, end in blocks:
        if family_spans and family_spans[-1][0] == family:
            family_spans[-1] = (family, family_spans[-1][1], end)
        else:
            family_spans.append((family, start, end))
    for family, start, end in family_spans:
        color = FAMILY_COLORS.get(family, "#333333")
        x0 = start - 0.5
        x1 = end - 0.5
        ax_family.plot(
            [x0, x0, x1, x1],
            [0.18, 0.42, 0.42, 0.18],
            color=color,
            lw=1.15,
            solid_capstyle="butt",
            clip_on=False,
        )
        ax_family.text(
            (x0 + x1) / 2.0,
            0.50,
            family_label(family),
            ha="center",
            va="bottom",
            fontsize=9,
            color=color,
            clip_on=False,
        )
    for _family, method, start, end in blocks:
        ax_method.text(
            (start + end - 1) / 2.0,
            0.92,
            method_label(method),
            ha="center",
            va="top",
            fontsize=7.5,
            color="#222222",
            clip_on=False,
        )

    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label("Mean z-score", fontsize=8)
    colorbar.ax.tick_params(labelsize=7, length=2, width=0.4)
    colorbar.outline.set_linewidth(0.4)
    return fig


def plot_regime_fingerprints(
    records: list[dict],
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """Save the sanitized regime-fingerprint heatmap (PDF, SVG, and PNG).

    Parameters
    ----------
    records
        Ensemble records with ``dataset_id`` and a descriptor ``matrix``.
    config
        Audit configuration. ``figure_dpi`` sets the PNG and the raster
        resolution embedded in the PDF.
    output_dir
        Directory that receives ``03_regime_fingerprints_heatmap``.
    lang
        Accepted for the shared figure API. Axis text is the English
        Table 1--3 catalog in :mod:`tsg.audit.publication_labels`.

    Returns
    -------
    pathlib.Path
        Path of the written PNG.
    """
    if lang not in {"en", "es"}:
        logger.warning("Unknown fingerprint lang=%s; using Table 1--3 labels", lang)
    z = regime_fingerprint_frame(records, config)
    fig = _render_regime_fingerprint(z)
    return _save(fig, output_dir / "03_regime_fingerprints_heatmap.png", config.figure_dpi)


def plot_family_ablation(
    classification: ClassificationResult,
    geometry: GeometryResult,
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
    note: str | None = None,
) -> Path:
    """Macro-F1 by ablation view (incl. similarity) and per-regime F1 bars.

    Parameters
    ----------
    note
        Optional subtitle (e.g. the B3 difficulty headline operating point).
    """
    views = ["visibility", "transition", "proximity", "similarity", "full"]
    n_regimes = len(config.regimes)
    # Wide canvas so 12 rotated regime names never collide.
    fig_w = max(14.0, 1.35 * n_regimes + 8.0)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(fig_w, 6.2),
        gridspec_kw={"width_ratios": [1.0, 1.55]},
    )

    ax = axes[0]
    x = np.arange(len(views))
    width = 0.55
    f1_means, f1_stds = [], []
    for view in views:
        m = next(
            (v for v in classification.views if v.view == view and v.model == "random_forest"),
            None,
        )
        f1_means.append(0.0 if m is None else m.macro_f1_mean)
        f1_stds.append(0.0 if m is None else m.macro_f1_std)
    ax.bar(
        x,
        f1_means,
        width,
        yerr=f1_stds,
        label=t("ablation_f1_label", lang),
        color="#4c78a8",
        capsize=3,
    )
    # Silhouette only global for full; show same reference line for context.
    ax.axhline(
        geometry.silhouette_global,
        color="#e15759",
        ls="--",
        label=t("ablation_silhouette", lang),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(views, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(t("ablation_title", lang))
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    ax = axes[1]
    full = classification.full_rf()
    if full is not None:
        regimes = list(config.regimes)
        vals = [full.f1_by_class.get(r, 0.0) for r in regimes]
        colors = [REGIME_COLORS.get(r, "#333") for r in regimes]
        xpos = np.arange(len(regimes), dtype=float)
        ax.bar(xpos, vals, color=colors, width=0.65)
        ax.axhline(
            0.90,
            color="#333",
            ls="--",
            lw=1,
            label=t("ablation_threshold", lang),
        )
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.7, len(regimes) - 0.3)
        ax.set_title(t("ablation_per_regime", lang))
        ax.set_xticks(xpos)
        tick_fs = 9 if n_regimes <= 8 else 7.5
        ax.set_xticklabels(regimes, rotation=45, ha="right", rotation_mode="anchor", fontsize=tick_fs)
        ax.tick_params(axis="x", pad=1)
        ax.legend(
            fontsize=8,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
        )
    if note:
        fig.suptitle(note, fontsize=10)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig.tight_layout()
    return _save(fig, output_dir / "04_family_ablation_scores.png", config.figure_dpi)


def plot_critical_pairs_boxplots(
    records: list[dict],
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """Compare degree-like descriptors for regimes appearing in ``critical_pairs``."""
    # Preserve first-seen order from the configured critical pairs.
    focus = list(
        dict.fromkeys(regime for pair in config.critical_pairs for regime in pair)
    )
    if not focus:
        focus = list(config.regimes[:3])
    descriptors = ["cv_k", "h_pk", "skew_k", "c_avg"]
    # Aggregate across visibility+proximity methods for degree stats.
    methods = ["NVG", "HVG", "RN", "kNN"]
    rows = []
    for rec in records:
        if rec["dataset_id"] not in focus:
            continue
        mat: pd.DataFrame = rec["matrix"]
        for desc in descriptors:
            vals = [float(mat.loc[desc, m]) for m in methods if m in mat.columns]
            rows.append(
                {
                    "dataset_id": rec["dataset_id"],
                    "descriptor": desc,
                    "value": float(np.nanmean(vals)),
                }
            )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()
    for ax, desc in zip(axes, descriptors):
        data = [df.loc[(df.descriptor == desc) & (df.dataset_id == r), "value"].to_numpy() for r in focus]
        bp = ax.boxplot(data, patch_artist=True)
        ax.set_xticks(range(1, len(focus) + 1))
        ax.set_xticklabels(focus, fontsize=8)
        for patch, regime in zip(bp["boxes"], focus):
            patch.set_facecolor(REGIME_COLORS.get(regime, "#ccc"))
            patch.set_alpha(0.7)
        ax.set_title(desc)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(t("critical_pairs_suptitle", lang))
    fig.tight_layout()
    return _save(fig, output_dir / "05_critical_pairs_boxplots.png", config.figure_dpi)


def _plot_importance_panel(
    ax: plt.Axes,
    frame: pd.DataFrame | None,
    *,
    xlabel: str,
    title: str,
    lang: str = "en",
) -> None:
    """Horizontal top-15 importance bars colored by TS2G family."""
    from matplotlib.patches import Patch

    if frame is None or frame.empty:
        ax.text(
            0.5,
            0.5,
            t("importance_no_data", lang),
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    top = frame.head(15).iloc[::-1]
    colors = [FAMILY_COLORS.get(str(f), "#777") for f in top["family"]]
    labels = [_short_feature_label(f) for f in top["feature"]]
    ax.barh(
        labels,
        top["importance_mean"].to_numpy(dtype=float),
        xerr=top["importance_std"].to_numpy(dtype=float),
        color=colors,
        ecolor="#555",
        capsize=2,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8)
    legend_handles = [
        Patch(facecolor=c, edgecolor="none", label=fam) for fam, c in FAMILY_COLORS.items()
    ]
    ax.legend(
        handles=legend_handles,
        title=t("importance_family", lang),
        fontsize=7,
        title_fontsize=8,
        loc="lower right",
        frameon=False,
    )


def plot_feature_importance(
    classification: ClassificationResult,
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """Top-15 RF Gini and logistic L2 importances side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    _plot_importance_panel(
        axes[0],
        classification.rf_gini_importance,
        xlabel="Gini impurity importance",
        title="A) Random Forest (Gini)",
        lang=lang,
    )
    _plot_importance_panel(
        axes[1],
        classification.logistic_l2_importance,
        xlabel=r"$\|\beta\|_2$ across classes",
        title="B) Logistic Regression L2 (coef. norm)",
        lang=lang,
    )
    fig.suptitle(t("importance_suptitle", lang), fontsize=11)
    fig.tight_layout()
    return _save(fig, output_dir / "06_feature_importance_top15.png", config.figure_dpi)


_FAMILY_VIEWS = ("visibility", "transition", "proximity", "similarity", "full")


def _short_pair_label(pair: str) -> str:
    """Compact critical-pair label for heatmap axes."""
    return pair.replace("__", " ↔ ")


def plot_critical_pairs_family_analysis(
    classification: ClassificationResult,
    geometry: GeometryResult,
    config: AuditConfig,
    output_dir: Path,
    *,
    lang: str = "en",
) -> Path:
    """Two-panel heatmaps: logistic confusion vs pair silhouette by family view."""
    pairs = [f"{a}__{b}" for a, b in config.critical_pairs]
    details = classification.critical_pair_details
    geo = geometry.critical_pair_geometry_by_view

    conf_logistic = np.full((len(pairs), len(_FAMILY_VIEWS)), np.nan, dtype=float)
    conf_rf = np.full((len(pairs), len(_FAMILY_VIEWS)), np.nan, dtype=float)
    sil = np.full((len(pairs), len(_FAMILY_VIEWS)), np.nan, dtype=float)
    fisher = np.full((len(pairs), len(_FAMILY_VIEWS)), np.nan, dtype=float)

    for i, pair in enumerate(pairs):
        for j, view in enumerate(_FAMILY_VIEWS):
            by_model = details.get(pair, {}).get(view, {})
            if "logistic" in by_model:
                conf_logistic[i, j] = float(by_model["logistic"].get("confusion_rate", np.nan))
            if "random_forest" in by_model:
                conf_rf[i, j] = float(
                    by_model["random_forest"].get("confusion_rate", np.nan)
                )
            g = geo.get(view, {}).get(pair, {})
            sil[i, j] = float(g.get("pair_silhouette", np.nan))
            fisher[i, j] = float(g.get("fisher_ratio", np.nan))

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4.5, 0.55 * len(pairs) + 2.5)))
    pair_labels = [_short_pair_label(p) for p in pairs]

    # Panel A — confusion rates (%); annotate RF when > 0.
    ax0 = axes[0]
    conf_pct = conf_logistic * 100.0
    im0 = ax0.imshow(conf_pct, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=50.0)
    ax0.set_xticks(range(len(_FAMILY_VIEWS)))
    ax0.set_xticklabels(list(_FAMILY_VIEWS), rotation=30, ha="right")
    ax0.set_yticks(range(len(pairs)))
    ax0.set_yticklabels(pair_labels, fontsize=8)
    ax0.set_xlabel(t("critical_pairs_family_xlabel", lang))
    ax0.set_ylabel(t("critical_pairs_family_ylabel", lang))
    ax0.set_title(t("critical_pairs_family_panel_a", lang), fontsize=10)
    for i in range(len(pairs)):
        for j in range(len(_FAMILY_VIEWS)):
            val = conf_pct[i, j]
            if np.isnan(val):
                text = "—"
            else:
                rf_val = conf_rf[i, j]
                if not np.isnan(rf_val) and rf_val > 0:
                    text = f"{val:.1f}\n({rf_val * 100.0:.1f})"
                else:
                    text = f"{val:.1f}"
            ax0.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="black" if (np.isnan(val) or val < 25) else "white",
            )
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="%")

    # Panel B — pair silhouette with Fisher ratio annotation.
    ax1 = axes[1]
    im1 = ax1.imshow(sil, aspect="auto", cmap="RdYlGn", vmin=-0.2, vmax=1.0)
    ax1.set_xticks(range(len(_FAMILY_VIEWS)))
    ax1.set_xticklabels(list(_FAMILY_VIEWS), rotation=30, ha="right")
    ax1.set_yticks(range(len(pairs)))
    ax1.set_yticklabels(pair_labels, fontsize=8)
    ax1.set_xlabel(t("critical_pairs_family_xlabel", lang))
    ax1.set_title(t("critical_pairs_family_panel_b", lang), fontsize=10)
    for i in range(len(pairs)):
        for j in range(len(_FAMILY_VIEWS)):
            s_val = sil[i, j]
            f_val = fisher[i, j]
            if np.isnan(s_val):
                text = "—"
                text_color = "black"
            else:
                if np.isnan(f_val):
                    text = f"{s_val:.2f}"
                elif np.isinf(f_val):
                    text = f"{s_val:.2f}\n(∞)"
                else:
                    text = f"{s_val:.2f}\n({f_val:.1f})"
                rgba = im1.cmap(im1.norm(float(s_val)))
                text_color = _text_color_from_rgba(rgba)
            ax1.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="silhouette")

    fig.suptitle(t("critical_pairs_family_suptitle", lang), fontsize=11)
    fig.tight_layout()
    return _save(
        fig,
        output_dir / "07_critical_pairs_family_analysis.png",
        config.figure_dpi,
    )


def generate_all_figures(
    *,
    records: list[dict],
    geometry: GeometryResult,
    classification: ClassificationResult,
    config: AuditConfig,
    output_dir: Path,
    lang: str = "en",
) -> list[Path]:
    paths = [
        plot_pca_projection(geometry, config, output_dir, lang=lang),
        plot_pca_projection_by_group(geometry, config, output_dir, lang=lang),
        plot_confusion_grid(classification, config, output_dir, lang=lang),
        plot_regime_fingerprints(records, config, output_dir, lang=lang),
        plot_family_ablation(classification, geometry, config, output_dir, lang=lang),
        plot_critical_pairs_boxplots(records, config, output_dir, lang=lang),
        plot_feature_importance(classification, config, output_dir, lang=lang),
        plot_critical_pairs_family_analysis(
            classification, geometry, config, output_dir, lang=lang
        ),
    ]
    return paths
