#!/usr/bin/env python3
"""Write manuscript Figure 8 and supplementary Figure S9."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure8 import PhaseMapFigure, load_figure8_data

logger = logging.getLogger(__name__)

_MATCHED = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "reports"
    / "rq5_causal_controls"
    / "tables"
    / "control2_summary.csv"
)


def main() -> None:
    """Render the RQ5 phase-map figure and the LR supplement."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    matched = _MATCHED if _MATCHED.exists() else None
    figure = PhaseMapFigure(load_figure8_data(matched_csv=matched))
    figure.save(figures / "Figure_8.pdf")
    figure.save_supplement(figures / "Figure_S9.pdf")


if __name__ == "__main__":
    main()
