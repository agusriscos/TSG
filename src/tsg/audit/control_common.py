"""Shared path guards and HTML reports for the final submission controls.

Every new control writes under ``outputs/controls_final/``. The primary
evaluation cell and the difficulty cache are read-only.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]

PRIMARY_CACHE_DIRS: tuple[Path, ...] = (
    _REPO_ROOT / "outputs" / "n1500_snr20_bundle",
    _REPO_ROOT / "outputs" / "reports" / "phase2_hard_frontiers",
)

# Twelve regimes of the published panel, in the order stored by the
# N=1500 information matrix. ``sine`` is not part of this panel.
PAPER_REGIMES: tuple[str, ...] = (
    "white_noise",
    "fbm_antipersistent",
    "brownian",
    "fbm_persistent",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "henon",
    "logistic_weak",
    "logistic",
    "regime_switching",
)

FEATURES_N1500 = (
    _REPO_ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "reports"
    / "phase2_information"
    / "data"
    / "features_clean.npz"
)
FEATURES_N500 = (
    _REPO_ROOT
    / "outputs"
    / "reports"
    / "phase2_hard_frontiers"
    / "data"
    / "difficulty"
    / "features_n500_snr20.npz"
)
TIMING_TABLE = (
    _REPO_ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "paper_bundle"
    / "tables"
    / "b1_timing.csv"
)
DOWNSAMPLE_DELTA = (
    _REPO_ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "paper_bundle"
    / "tables"
    / "b4_inv_delta_f1_by_method.csv"
)
DOWNSAMPLE_DRIFT = (
    _REPO_ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "paper_bundle"
    / "tables"
    / "b4_inv_stability_matrix_by_method.csv"
)
BROJA_DECISION = (
    _REPO_ROOT / "outputs" / "reports" / "rq2_broja_controls" / "tables" / "decision.json"
)
PUBLISHED_SII = (
    _REPO_ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "rq2_phase1_diagnostics"
    / "diag2_sii_off_ceiling.csv"
)


def repo_root() -> Path:
    """Return the repository root."""
    return _REPO_ROOT


def refuse_primary_cache(output_dir: Path) -> Path:
    """Reject an output directory that would overwrite a published cache.

    Parameters
    ----------
    output_dir
        Destination the control is about to create.

    Returns
    -------
    Path
        The resolved destination.
    """
    resolved = Path(output_dir).resolve()
    for primary in PRIMARY_CACHE_DIRS:
        locked = primary.resolve()
        if resolved == locked or locked in resolved.parents:
            raise RuntimeError(
                f"Refusing to write {resolved} inside the primary cache {locked}"
            )
    return resolved


def write_control_html(
    path: Path,
    *,
    title: str,
    paragraphs: list[str],
    tables: dict[str, pd.DataFrame],
    figure_png: bytes | None = None,
    slug: str | None = None,
) -> Path:
    """Write a self-contained HTML report and a copy under ``outputs/reports``.

    Parameters
    ----------
    path
        HTML path inside the control directory.
    title
        Document title.
    paragraphs
        Plain-text paragraphs. They are HTML-escaped.
    tables
        Named frames rendered with :meth:`pandas.DataFrame.to_html`.
    figure_png
        Optional Matplotlib PNG embedded as Base64.
    slug
        Filename stem for the copy in ``outputs/reports``.
    """
    import html as html_lib

    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'><head><meta charset='utf-8'/>",
        f"<title>{html_lib.escape(title)}</title>",
        "<style>body{font-family:sans-serif;margin:1.5rem;color:#1c1a16}"
        "table{border-collapse:collapse;margin:1rem 0;font-size:13px}"
        "th,td{border-bottom:1px solid #ddd;padding:4px 8px;text-align:right}"
        "th:first-child,td:first-child{text-align:left}"
        "h1{font-size:1.4rem} img{max-width:100%}</style></head><body>",
        f"<h1>{html_lib.escape(title)}</h1>",
    ]
    for paragraph in paragraphs:
        parts.append(f"<p>{html_lib.escape(paragraph)}</p>")
    if figure_png:
        encoded = base64.b64encode(figure_png).decode("ascii")
        parts.append(f"<img alt='control figure' src='data:image/png;base64,{encoded}'/>")
    for name, frame in tables.items():
        parts.append(f"<h2>{html_lib.escape(name)}</h2>")
        parts.append(frame.to_html(index=False, float_format=lambda v: f"{v:.6g}"))
    parts.append("</body></html>")
    text = "\n".join(parts)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if slug:
        reports = _REPO_ROOT / "outputs" / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        copy = reports / f"controls_final_{slug}.html"
        copy.write_text(text, encoding="utf-8")
        logger.info("Wrote HTML report %s and %s", path, copy)
    else:
        logger.info("Wrote HTML report %s", path)
    return path
