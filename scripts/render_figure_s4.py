#!/usr/bin/env python3
"""Write supplementary Figure S4 to ``paper/latex/figures/Figure_S4.pdf``."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s4 import ManuscriptFigureS4

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the MMI companion to manuscript Figure 4(a)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    destination = (
        Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures" / "Figure_S4.pdf"
    )
    ManuscriptFigureS4().save(destination)


if __name__ == "__main__":
    main()
