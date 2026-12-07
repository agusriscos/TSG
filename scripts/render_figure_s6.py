#!/usr/bin/env python3
"""Write supplementary Figure S6 to ``paper/latex/figures/Figure_S6.pdf``."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s6 import FamilyInvarianceFigure

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the family-level RQ4 invariance matrix for the supplement."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    destination = (
        Path(__file__).resolve().parents[1]
        / "paper"
        / "latex"
        / "figures"
        / "Figure_S6.pdf"
    )
    FamilyInvarianceFigure().save(destination)


if __name__ == "__main__":
    main()
