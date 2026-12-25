"""NAPLAN essays are marked with ACARA's ten official criteria."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import naplan_writing
from naplan_writing import (
    MAXIMUM, NARRATIVE, PERSUASIVE, RUBRICS, build_prompt, find_text_type, level, mark,
)
from writing_marking import MarkingError, category_marks, max_score, writing_percent

ESSAY = "It rained all day and we went out to play in it."


def naplan_reply(text_type=NARRATIVE, lost=0, only=None, **changes):
    """Full marks less `lost` marks for spelling, or `only` this many marks in all."""
    categories = {
        key: {"score": maximum, "strengths": ["Clear"], "improvements": ["Vary sentences"]}
        for key, (_, maximum) in RUBRICS[text_type].items()
    }
    categories["spelling"]["score"] -= lost
    if only is not None:
        for item in categories.values():
            item["score"] = min(item["score"], only)
            only -= item["score"]
    return json.dumps({"text_type": text_type, "categories": categories,
                       "teacher_feedback": "Good work.", **changes})


def test_the_official_criteria_and_marks():
    shared = {"audience": 6, "text_structure": 4, "ideas": 5, "vocabulary": 5, "cohesion": 4,
              "sentence_structure": 6, "punctuation": 5, "spelling": 6}
    marks = {kind: {key: most for key, (_, most) in RUBRICS[kind].items()} for kind in RUBRICS}
    assert marks[NARRATIVE] == {**shared, "character_and_setting": 4, "paragraphing": 2}
    assert marks[PERSUASIVE] == {**shared, "persuasive_devices": 4, "paragraphing": 3}
    assert MAXIMUM == {NARRATIVE: 47, PERSUASIVE: 48}


@pytest.mark.parametrize("topic, question, text_type", [
    ("Narrative", "Write about rain.", NARRATIVE),
    ("Persuasive Writing", "Should stories be read at school?", PERSUASIVE),
    ("Rain", "Write a story about a storm.", NARRATIVE),
    ("Pets", "Convince your principal to allow pets.", PERSUASIVE),
    ("Rain", "Write about rain.", None),
    ("Books", "Convince readers that this story is the best.", None),
    (None, None, None),
])
def test_text_type_comes_from_the_topic_then_the_question(topic, question, text_type):
    assert find_text_type(topic, question) == text_type


def test_the_ai_gets_only_the_criteria_it_needs():
    story = build_prompt("Q", ESSAY, NARRATIVE)
    assert "character_and_setting" in story and "persuasive_devices" not in story
    either = build_prompt("Q", ESSAY)
    assert "character_and_setting" in either and "persuasive_devices" in either
    assert ESSAY in story


def test_the_total_is_added_up_here_and_not_taken_from_the_ai():
    evaluation = mark(lambda prompt: naplan_reply(lost=2, overall_score=3),
                      "Narrative", "Q", ESSAY, "Year 5")
    assert evaluation["overall_score"] == 45
    assert evaluation["max_score"] == 47
    assert evaluation["categories"]["spelling"]["score"] == 4
    assert evaluation["categories"]["spelling"]["max_score"] == 6
    assert writing_percent(45, evaluation) == 95.74


def test_the_ai_chooses_the_text_type_when_the_task_is_not_clear():
    evaluation = mark(lambda prompt: naplan_reply(PERSUASIVE), "Rain", "Q", ESSAY, "Year 5")
    assert (evaluation["text_type"], evaluation["overall_score"]) == (PERSUASIVE, 48)


@pytest.mark.parametrize("bad", [
    naplan_reply(PERSUASIVE),       # persuasive criteria for a narrative task
    naplan_reply(categories={}),
    naplan_reply(lost=7),           # below zero
    naplan_reply(lost=-1),          # above the highest mark
    "Sorry, I cannot do that.",
])
def test_unusable_marks_are_asked_for_again(bad):
    replies = [bad, naplan_reply()]
    assert mark(lambda prompt: replies.pop(0), "Narrative", "Q", ESSAY, "5")["overall_score"] == 47
    with pytest.raises(MarkingError):
        mark(lambda prompt: bad, "Narrative", "Q", ESSAY, "5")


@pytest.mark.parametrize("essay", ["", None, "<p></p>", "<p>I like rain</p>"])
def test_a_blank_essay_gets_zero_without_the_ai(essay):
    evaluation = mark(None, "Persuasive", "Q", essay, "Year 7")
    assert (evaluation["overall_score"], evaluation["max_score"]) == (0, 48)
    assert len(evaluation["categories"]) == 10
    assert evaluation["selective_readiness_band"] == "Needs additional support"


@pytest.mark.parametrize("year, developing, strong, exceeding", [
    ("Year 3", 12, 17, 25), ("5", 18, 22, 30), (7, 21, 26, 34), ("Year 9", 23, 29, 36),
    ("Year 2", 12, 17, 25), ("Year 4", 18, 22, 30), ("Year 10", 23, 29, 36),
])
def test_levels_follow_the_published_table(year, developing, strong, exceeding):
    names = naplan_writing.LEVELS
    for start, below, reached in zip((developing, strong, exceeding), names, names[1:]):
        assert (level(start - 1, year), level(start, year)) == (below, reached)


def test_level_without_a_year():
    assert level(30, None) == "Level not available"


def test_other_essays_stay_out_of_25():
    earlier = {"overall_score": 20, "categories": {"ideas_content": {"score": 4}}}
    assert max_score(earlier) == max_score(None) == 25
    assert writing_percent(20, earlier) == 80
    assert [row[:3] for row in category_marks(earlier)][1] == ("Ideas & Content", 4, 5)
    official = mark(lambda prompt: naplan_reply(), "Narrative", "Q", ESSAY, "5")
    assert category_marks(official)[0][:3] == ("Audience", 6, 6)
