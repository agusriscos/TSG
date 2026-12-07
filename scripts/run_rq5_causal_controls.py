#!/usr/bin/env python3
"""Run the RQ5 causal controls (connectivity, cardinality, correlation bound).

The grid, seeds and unsupervised sanitization match the published light RQ5
sweep. Feature matrices are cached under the output directory. A failed
reproduction lock stops the run before the mechanistic controls are read.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tsg.audit.artifacts import default_workers
from tsg.audit.phase_maps import _limit_blas_threads
from tsg.audit.rq5_causal_controls import RQ5CausalControlConfig, RQ5CausalControlPipeline
from tsg.utils.logging import setup_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "reports" / "rq5_causal_controls"
DEFAULT_PUBLISHED = (
    ROOT
    / "outputs"
    / "n1500_snr20_bundle"
    / "paper_bundle"
    / "tables"
    / "b5_phase_phase_map_f1.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--published-f1", type=Path, default=DEFAULT_PUBLISHED)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Rebuild cell feature matrices even when a cache file exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    _limit_blas_threads()
    workers = default_workers() if args.workers is None else max(1, int(args.workers))
    config = RQ5CausalControlConfig.paper_defaults(
        args.output_dir,
        args.published_f1,
        n_workers=workers,
    )
    pipeline = RQ5CausalControlPipeline(config)
    result = pipeline.run(overwrite_cache=bool(args.overwrite_cache))
    logger.info("\n%s", result.get("summary", ""))
    if not result.get("lock_passed", False):
        sys.exit(2)


if __name__ == "__main__":
    main()
