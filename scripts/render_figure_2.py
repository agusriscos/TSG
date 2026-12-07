#!/usr/bin/env python3
"""Write manuscript Figure 2 and supplementary Figure S8."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from tsg.audit.manuscript_figure2 import (
    ManuscriptFigure2,
    ManuscriptFigureS8,
    load_figure2_data,
)

logger = logging.getLogger(__name__)


def _print_s8_validation(summary: dict) -> None:
    """Emit a compact Figure S8 numerical validation report."""
    anchors = summary["anchors"]
    sim = anchors["similarity_fbm_brownian"]
    trans = anchors["transition"]
    lines = [
        "=== Figure S8 validation ===",
        f"row sums 100% / multiples of 5%: {summary['row_sums_100']}",
        (
            "Similarity fBm↔Brownian: "
            f"{sim['fbm_persistent->brownian_pct']:.0f}% / "
            f"{sim['brownian->fbm_persistent_pct']:.0f}% "
            f"(mutual {sim['mutual_mean_pct']:.1f}%)"
        ),
        (
            "Transition ARMA↔Lorenz: "
            f"{trans['arma_correlated->lorenz_pct']:.0f}% / "
            f"{trans['lorenz->arma_correlated_pct']:.0f}% "
            f"(mutual {trans['mutual_mean_pct']:.1f}%); "
            f"regime-switching recall {trans['regime_switching_recall_pct']:.0f}%"
        ),
        f"Fig. S3(a) family--pair mutual points: {summary['mutual_family_pair_points']}",
        (
            "Macro-F1 vs Table 4 Panel A: "
            + ", ".join(
                f"{view}={value:.3f}"
                for view, value in summary["macro_f1_vs_table4"].items()
            )
        ),
        f"WCAG ink for cells 55 and 60: {summary['contrast_55_60']}",
        f"Descriptor counts: {summary['descriptor_counts']}",
        "ALL ASSERTS PASSED",
    ]
    report = "\n".join(lines)
    logger.info("%s", report)
    print(report)


def main() -> None:
    """Render regime discriminability from the cached evaluation cell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=("all", "figure2", "s8"),
        default="all",
        help="Restrict rendering to one manuscript figure (default: both).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    data = load_figure2_data()
    if args.only in {"all", "figure2"}:
        ManuscriptFigure2(data).save(figures / "Figure_2.pdf")
    if args.only in {"all", "s8"}:
        figure_s8 = ManuscriptFigureS8(data)
        figure_s8.save(figures / "Figure_S8.pdf")
        if figure_s8.last_validation is not None:
            _print_s8_validation(figure_s8.last_validation)


if __name__ == "__main__":
    main()
