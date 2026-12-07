#!/usr/bin/env python3
"""Write manuscript Figure 1 to ``paper/latex/figures/Figure_1.pdf``."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure1 import PipelineSchematic

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the pipeline schematic next to the manuscript sources."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    destination = (
        Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures" / "Figure_1.pdf"
    )
    PipelineSchematic().save(destination)


if __name__ == "__main__":
    main()
