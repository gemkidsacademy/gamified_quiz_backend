import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from writing_marking import CATEGORIES, MarkingError, mark_writing, parse_evaluation, writing_percent


def reply(score=20, **changes):
    evaluation = {
        "overall_score": score,
        "categories": {
            key: {"score": 4, "strengths": ["Clear"], "improvements": ["Vary sentences"]}
            for key in CATEGORIES
        },
        "teacher_feedback": "Good work.",
    }
    evaluation.update(changes)
    return json.dumps(evaluation)


def test_writing_percent():
    assert writing_percent(20) == 80
    assert writing_percent(0) == 0


@pytest.mark.parametrize("wrapped", [
    "{}",
    "```json\n{}\n```",
    "Here are the marks:\n{}\nThank you.",
])
def test_text_around_the_json_is_ignored(wrapped):
    assert parse_evaluation(wrapped.replace("{}", reply()), "OC")["overall_score"] == 20


@pytest.mark.parametrize("score, band", [
    (25, "Strong OC standard – very competitive"),
    (22, "Strong OC standard – very competitive"),
    (21, "On track for OC with minor improvements"),
    (14, "Developing – OC readiness needs strengthening"),
    (10, "Below OC standard – significant improvement needed"),
    (9, "Well below OC standard at this stage"),
])
def test_band_comes_from_the_score_not_the_ai(score, band):
    text = reply(score, selective_readiness_band="Anything")
    assert parse_evaluation(text, "OC")["selective_readiness_band"] == band


def test_categories_may_use_their_full_names():
    named = {label: {"score": "3", "strengths": "Clear", "improvements": []}
             for label in CATEGORIES.values()}
    marks = parse_evaluation(reply(categories=named), "OC")["categories"]
    assert set(marks) == set(CATEGORIES)
    assert marks["ideas_content"] == {"score": 3, "strengths": ["Clear"], "improvements": []}


@pytest.mark.parametrize("bad", [
    None, "", "Sorry, I cannot mark this.", "{not json}",
    reply(26), reply(-1), reply(None), reply("good"), reply(categories={}), reply(categories=None),
])
def test_unusable_replies_are_refused(bad):
    with pytest.raises(MarkingError):
        parse_evaluation(bad, "OC")


def test_marking_is_tried_again():
    replies = iter(["oops", reply(18)])
    assert mark_writing(lambda: next(replies), "OC")["overall_score"] == 18


def test_marking_gives_up_after_three_tries():
    calls = []

    def ask():
        calls.append(1)
        raise TimeoutError

    with pytest.raises(MarkingError):
        mark_writing(ask, "OC")
    assert len(calls) == 3
