#!/usr/bin/env python3
"""Write supplementary Figure S2."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s2 import ManuscriptFigureS2, load_figure_s2_data

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the clean-geometry companion to manuscript Figure 3(a)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    ManuscriptFigureS2(load_figure_s2_data()).save(figures / "Figure_S2.pdf")


if __name__ == "__main__":
    main()
