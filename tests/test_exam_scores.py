from types import SimpleNamespace

import exam_scores


def answer(is_correct, selected_option, topic="Logic"):
    return SimpleNamespace(is_correct=is_correct, selected_option=selected_option, topic=topic)


ROWS = [answer(True, "B"), answer(True, "B", "Patterns"), answer(False, "A"),
        answer(False, None), answer(None, None), answer(False, " ")]


def test_blank_answers_count_towards_the_score_but_not_the_accuracy():
    assert exam_scores.count_answers(ROWS) == {
        "total": 6, "attempted": 3, "correct": 2, "incorrect": 1, "not_attempted": 3,
        "score": 33.33, "accuracy": 66.67}


def test_nothing_answered_is_zero():
    counts = exam_scores.count_answers([answer(None, None)])
    assert (counts["score"], counts["accuracy"]) == (0, 0)
    assert exam_scores.count_answers([])["score"] == 0


def test_topics_are_counted_on_their_own():
    topics = exam_scores.count_answers_by_topic(ROWS)
    assert [(t["topic"], t["total"], t["score"], t["accuracy"]) for t in topics] == [
        ("Logic", 5, 20, 50), ("Patterns", 1, 100, 100)]


def test_reading_answers_are_called_something_else():
    blank = SimpleNamespace(is_correct=False, selected_answer=None)
    assert not exam_scores.was_attempted(blank)
    assert exam_scores.was_attempted(SimpleNamespace(is_correct=False, selected_answer="A"))
