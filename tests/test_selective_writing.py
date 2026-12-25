"""Selective essays are marked in the Department's two sets, out of 15 and 10."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from selective_writing import RUBRIC, build_prompt, mark
from writing_marking import MarkingError, category_marks

ESSAY = "It rained all day and we went out to play in it."


def selective_reply(score=25, **changes):
    """Set A gets as much of the score as it can."""
    marks = {"set_a": min(score, 15), "set_b": max(score - 15, 0)}
    return json.dumps({
        "categories": {
            key: {"score": mark, "strengths": ["Content: clear."],
                  "improvements": ["Spelling: check harder words."]}
            for key, mark in marks.items()},
        "teacher_feedback": "Good work.", **changes})


def test_the_two_sets():
    assert [maximum for _, maximum in RUBRIC.values()] == [15, 10]


def test_the_total_and_band_come_from_the_two_marks():
    evaluation = mark(lambda prompt: selective_reply(18, overall_score=3), "Letter", "Q", ESSAY)
    assert (evaluation["overall_score"], evaluation["max_score"]) == (18, 25)
    assert evaluation["selective_readiness_band"].startswith("On track for Selective")
    assert [row[1:3] for row in category_marks(evaluation)] == [(15, 15), (3, 10)]
    assert "text_type" not in evaluation  # that marks a NAPLAN essay


def test_the_ai_is_told_the_task_and_the_form():
    prompt = build_prompt("Write to your principal.", ESSAY, "Letter")
    assert all(words in prompt for words in ("Write to your principal.", "Letter", ESSAY))


@pytest.mark.parametrize("bad", [selective_reply(26), selective_reply(categories={}), "Sorry."])
def test_unusable_marks_are_asked_for_again(bad):
    replies = [bad, selective_reply(20)]
    assert mark(lambda prompt: replies.pop(0), "Letter", "Q", ESSAY)["overall_score"] == 20
    with pytest.raises(MarkingError):
        mark(lambda prompt: bad, "Letter", "Q", ESSAY)


@pytest.mark.parametrize("essay", ["", None, "<p>I like rain</p>"])
def test_a_blank_essay_gets_zero_without_the_ai(essay):
    evaluation = mark(None, "Letter", "Q", essay)
    assert (evaluation["overall_score"], evaluation["max_score"]) == (0, 25)
