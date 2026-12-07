#!/usr/bin/env python3
"""Write supplementary Figure S3."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s3 import ManuscriptFigureS3, load_figure_s3_data

logger = logging.getLogger(__name__)


def main() -> None:
    """Render the confusion and LR–RF companion to manuscript Figure 3(a)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    ManuscriptFigureS3(load_figure_s3_data()).save(figures / "Figure_S3.pdf")


if __name__ == "__main__":
    main()
