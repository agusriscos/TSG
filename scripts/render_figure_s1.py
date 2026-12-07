#!/usr/bin/env python3
"""Write supplementary Figure S1."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s1 import ManuscriptFigureS1, load_figure_s1_data

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the macro-group PCA companion to manuscript Figure 2(a)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    ManuscriptFigureS1(load_figure_s1_data()).save(figures / "Figure_S1.pdf")


if __name__ == "__main__":
    main()
