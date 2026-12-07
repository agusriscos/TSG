#!/usr/bin/env python3
"""Write supplementary Figure S7 to ``paper/latex/figures/Figure_S7.pdf``."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s7 import ManuscriptFigureS7

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the mean z-score regime fingerprint for the supplement."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    destination = (
        Path(__file__).resolve().parents[1]
        / "paper"
        / "latex"
        / "figures"
        / "Figure_S7.pdf"
    )
    ManuscriptFigureS7().save(destination)


if __name__ == "__main__":
    main()
