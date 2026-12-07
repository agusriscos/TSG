"""Figure S5: stored four-class Macro-F1, RF confusion, vector PDF."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Rectangle

from tsg.audit.manuscript_figure_s5 import (
    _CLASSES,
    _LR,
    _MIN_FONT,
    _RF,
    _VIEWS,
    ManuscriptFigureS5,
    _score,
    _three_decimals,
    default_features_path,
    load_figure_s5_data,
    refit_cached_four_class,
)

# Diagonal out-of-fold counts (Original, Shuffled, FT, IAAFT) locked to the
# refit that reproduced b2_surr_multiclass_f1.csv to 1e-15.
_DIAGONAL_COUNTS: dict[str, tuple[int, int, int, int]] = {
    "visibility": (94, 115, 77, 70),
    "proximity": (94, 104, 105, 79),
    "transition": (80, 126, 55, 58),
    "similarity": (87, 118, 65, 55),
    "full": (95, 107, 110, 84),
}
_FORBIDDEN = (
    "white_noise",
    "arma_correlated",
    "nvg_c",
    "TODO",
    "chance = 0.5",
)


def _blob(fig: plt.Figure) -> str:
    return "\n".join(text.get_text() for text in fig.findobj(plt.Text))


def test_scores_and_confusion_match_the_rq3_tables() -> None:
    data = load_figure_s5_data()
    assert [row.view for row in data.scores if row.model == _RF] == list(_VIEWS)
    printed = {
        (row.view, row.model): _three_decimals(row.mean) for row in data.scores
    }
    assert printed[("visibility", _RF)] == "0.631"
    assert printed[("visibility", _LR)] == "0.595"
    assert printed[("proximity", _RF)] == "0.682"
    assert printed[("proximity", _LR)] == "0.670"
    assert printed[("transition", _RF)] == "0.553"
    assert printed[("transition", _LR)] == "0.492"
    assert printed[("similarity", _RF)] == "0.569"
    assert printed[("similarity", _LR)] == "0.507"
    assert printed[("full", _RF)] == "0.707"
    assert printed[("full", _LR)] == "0.694"
    assert _score(data, "transition", _LR).mean < _score(data, "full", _RF).mean
    for view, expected in _DIAGONAL_COUNTS.items():
        counts = data.counts[view]
        diagonal = tuple(int(counts.loc[label, label]) for label in _CLASSES)
        assert diagonal == expected
        assert list(counts.index) == list(_CLASSES)
        assert list(counts.columns) == list(_CLASSES)
        recall = data.confusion[view].to_numpy(dtype=float)
        assert np.allclose(recall.sum(axis=1), 1.0)


def test_refit_on_the_feature_cache_matches_stored_scores_and_counts() -> None:
    path = default_features_path()
    if not path.is_file():
        pytest.skip("RQ3 feature cache is local and not present")
    data = load_figure_s5_data()
    fitted = refit_cached_four_class(path)
    for view in _VIEWS:
        for model in (_RF, _LR):
            stored = _score(data, view, model)
            metrics = fitted[view][model]
            # The bundle CSV keeps ten decimals; the refit is the full float.
            assert metrics.macro_f1_mean == pytest.approx(stored.mean, abs=5e-11)
            assert metrics.macro_f1_std == pytest.approx(stored.std, abs=5e-11)
        counts = fitted[view][_RF].confusion.reindex(index=list(_CLASSES), columns=list(_CLASSES))
        assert counts.to_numpy().tolist() == data.counts[view].to_numpy().tolist()


def test_figure_s5_labels_bars_and_no_text_overlap() -> None:
    data = load_figure_s5_data()
    fig = ManuscriptFigureS5(data).build()
    try:
        blob = _blob(fig)
        for token in (
            "(a)",
            "(b)",
            "Macro-F1",
            "chance = 0.25",
            "RF",
            "LR",
            "Visibility",
            "Proximity",
            "Transition",
            "Similarity",
            "Full",
            "Orig.",
            "Shuf.",
            "FT",
            "IAAFT",
            "True class",
            "Predicted class",
            "Recall (%)",
            "0.553",
            "0.707",
            "0.492",
            "0.694",
        ):
            assert token in blob, token
        for forbidden in _FORBIDDEN:
            assert forbidden not in blob
        assert fig.get_suptitle() in {"", None}
        heights = sorted(
            float(patch.get_height())
            for patch in fig.axes[0].patches
            if isinstance(patch, Rectangle) and patch.get_height() > 0.2
        )
        expected = sorted(row.mean for row in data.scores)
        assert heights == pytest.approx(expected, abs=1e-12)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [
            (text.get_text(), text.get_window_extent(renderer), text.get_fontsize())
            for text in fig.findobj(plt.Text)
            if text.get_text().strip() and text.get_visible()
        ]
        assert boxes
        assert min(size for _, _, size in boxes) >= _MIN_FONT - 1e-6
        for index, (left_text, left_box, _) in enumerate(boxes):
            for right_text, right_box, _ in boxes[index + 1 :]:
                overlap_x = min(left_box.x1, right_box.x1) - max(left_box.x0, right_box.x0)
                overlap_y = min(left_box.y1, right_box.y1) - max(left_box.y0, right_box.y0)
                assert overlap_x <= 1.5 or overlap_y <= 1.5, (
                    left_text,
                    right_text,
                    overlap_x,
                    overlap_y,
                )
    finally:
        plt.close(fig)


def test_figure_s5_pdf_embeds_fonts(tmp_path: Path) -> None:
    destination = tmp_path / "Figure_S5.pdf"
    ManuscriptFigureS5().save(destination)
    raw = destination.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Subtype /Image" in raw
    assert b"DejaVuSans" in raw
    assert b"/Subtype /Type3" not in raw
    match = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert match is not None
    width = float(match.group(1))
    height = float(match.group(2))
    assert 450.0 < width < 540.0
    assert height < width
