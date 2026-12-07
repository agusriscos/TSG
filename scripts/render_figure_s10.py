#!/usr/bin/env python3
"""Write supplementary Figure S10 from the RQ5 causal-control tables."""

from __future__ import annotations

import logging
from pathlib import Path

from tsg.audit.manuscript_figure_s10 import save_figure_s10

logger = logging.getLogger(__name__)

_TABLES = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "reports"
    / "rq5_causal_controls"
    / "tables"
)


def main() -> None:
    """Render the three-panel RQ5 control figure."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    figures = Path(__file__).resolve().parents[1] / "paper" / "latex" / "figures"
    save_figure_s10(_TABLES, figures / "Figure_S10.pdf")


if __name__ == "__main__":
    main()
