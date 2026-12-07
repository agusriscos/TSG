#!/usr/bin/env python3
"""Write manuscript Figure 3 to ``paper/latex/figures/Figure_3.pdf``."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure3 import ManuscriptFigure3, load_figure3_data

logger = logging.getLogger(__name__)


def main() -> None:
    """Render critical frontiers and intrinsic attribution from cached audits."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    destination = (
        Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures" / "Figure_3.pdf"
    )
    data = load_figure3_data()
    ManuscriptFigure3(data).save(destination)


if __name__ == "__main__":
    main()
