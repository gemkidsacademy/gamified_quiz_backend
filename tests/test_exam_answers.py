"""The answer key and the names of Reading skills (exam_answers.py)."""
import pytest

from exam_answers import hide_answers, reading_label, reading_topic


def test_the_answer_key_is_removed_at_every_depth_without_changing_the_exam():
    exam = {"questions": [
        {"q_id": 1, "correct": "B", "options": {"A": "x"}},
        {"exam_bundle": {"correct_answer": ["A"], "question_blocks": [
            {"correct_answers": ["wet"], "questions": [{"question": "Sun?", "correct": ["B"]}]}]}},
    ]}
    before = repr(exam)

    @hide_answers
    def start():
        return exam

    assert start() == {"questions": [
        {"q_id": 1, "options": {"A": "x"}},
        {"exam_bundle": {"question_blocks": [{"questions": [{"question": "Sun?"}]}]}},
    ]}
    assert repr(exam) == before


@pytest.mark.parametrize("section, topic, label", [
    ({"question_type": "main_idea"}, "main_idea", "Main Idea and Summary"),
    ({"topic": "Main Idea and Summary"}, "main_idea", "Main Idea and Summary"),
    ({"question_type": "literary"}, "literary_analysis", "Literary Analysis"),
    ({"topic": "Literary Analysis"}, "literary_analysis", "Literary Analysis"),
    ({"question_type": "dropdown_cloze", "topic": "Anything"}, "dropdown_cloze", "Dropdown Cloze"),
    ({"question_type": "extract_matching"}, "extract_matching", "Extract Matching"),
    ({"question_type": "gapped_text"}, "gapped_text", "Gapped Text"),
    ({"question_type": "comparative_analysis"}, "comparative_analysis", "Comparative Analysis"),
    ({}, "other", "Other"),
])
def test_every_reading_skill_has_its_own_name(section, topic, label):
    assert reading_topic(section) == topic
    assert reading_label(section) == label
