#!/usr/bin/env python3
"""Write manuscript Figure 6 to ``paper/latex/figures/Figure_6.pdf``."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure6 import SurrogateDecompositionFigure

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the RQ3 surrogate figure next to the manuscript sources."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    destination = (
        Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures" / "Figure_6.pdf"
    )
    SurrogateDecompositionFigure().save(destination)


if __name__ == "__main__":
    main()
