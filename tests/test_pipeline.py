import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predict import credibility, predict  # noqa: E402
from prepare_dataset import build, strip_source_markers  # noqa: E402


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("WASHINGTON (Reuters) - The Senate voted.", "The Senate voted."),
        ("BEIJING/SEOUL (Reuters) - Talks resumed.", "Talks resumed."),
        ("He told Reuters on Monday", "He told on Monday"),
        ("Big rally [VIDEO]", "Big rally"),
        ("A plain sentence stays the same.", "A plain sentence stays the same."),
    ],
)
def test_source_markers_are_removed(raw, clean):
    assert strip_source_markers(raw) == clean


def frame():
    return pd.DataFrame(
        {
            "title": ["A", "A again", "B", "C"],
            "text": ["PARIS (Reuters) - Same story.", "same story", "Another story.", ""],
            "label": [1, 1, 0, 0],
        }
    )


def test_duplicates_and_empty_bodies_are_dropped():
    out = build(frame())
    assert len(out) == 2
    assert not out["text"].str.contains("Reuters").any()


def test_keep_leaks_reproduces_the_original_data():
    out = build(frame(), keep_leaks=True)
    assert len(out) == 4
    assert out["text"].str.contains("Reuters").any()


def test_credibility_bands():
    assert [credibility(p) for p in (0.9, 0.75, 0.5, 0.4, 0.1)] == [
        "Likely real", "Likely real", "Uncertain", "Uncertain", "Likely fake",
    ]


def test_saved_model_scores_text():
    result = predict("The minister said on Tuesday that parliament would vote on the budget next week.")
    assert 0 <= result["p_real"] <= 1


def test_text_that_is_only_source_markers_is_rejected():
    with pytest.raises(ValueError):
        predict("(Reuters) - ")
