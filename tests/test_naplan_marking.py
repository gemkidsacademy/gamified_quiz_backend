"""How each NAPLAN question type is marked."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import naplan_marking as marking
from naplan_marking import LANGUAGE_CONVENTIONS, NUMERACY

PAIRS = [{"left": "mass", "right": "kilograms"}, {"left": "length", "right": "metres"}]
LETTERS = {"A": "two", "B": "three", "C": "four"}


def mark(subject, question_type, correct, answer, options=None):
    question = {"question_type": question_type, "correct_answer": correct, "options": options}
    return marking.mark_answer(subject, question, answer)


def right(*args, **kwargs):
    return mark(*args, **kwargs)[0]


both = pytest.mark.parametrize("subject", [NUMERACY, LANGUAGE_CONVENTIONS])


# --------------------------------------------- Numeracy, Language Conventions

@pytest.mark.parametrize("correct", ["B", "b", {"value": "B"}, "{'value': 'B'}", ["B"], "three"])
def test_choice_sent_as_a_letter_or_as_words(correct):
    assert right(NUMERACY, 1, correct, "B", LETTERS)
    assert not right(NUMERACY, 1, correct, "A", LETTERS)
    for subject, question_type in ((NUMERACY, 5), (LANGUAGE_CONVENTIONS, 1), (LANGUAGE_CONVENTIONS, 5)):
        assert mark(subject, question_type, correct, "three", LETTERS) == (True, "three", "three")
        assert not right(subject, question_type, correct, "two", LETTERS)


def test_the_word_a_is_not_mistaken_for_option_a():
    options = {"A": "an", "B": "a", "C": "the"}
    assert right(LANGUAGE_CONVENTIONS, 1, "B", "a", options)
    assert not right(LANGUAGE_CONVENTIONS, 1, "A", "a", options)
    assert right(LANGUAGE_CONVENTIONS, 1, "A", "an", options)
    assert right(LANGUAGE_CONVENTIONS, 7, "a", "a")


def test_capital_letters_matter_when_they_are_the_choice():
    options = {"A": "monday", "B": "Monday"}
    assert right(LANGUAGE_CONVENTIONS, 1, "B", "Monday", options)
    assert not right(LANGUAGE_CONVENTIONS, 1, "B", "monday", options)


@pytest.mark.parametrize("answer", ["C", "2"])
def test_picture_choice_by_letter_or_by_position(answer):
    pictures = {"A": "1.png", "B": "2.png", "C": "3.png"}
    assert right(LANGUAGE_CONVENTIONS, 6, "C", answer, pictures)
    assert right(LANGUAGE_CONVENTIONS, 6, {"value": "C"}, answer, None)
    assert not right(LANGUAGE_CONVENTIONS, 6, "B", answer, pictures)


@both
@pytest.mark.parametrize("correct", [["B", "D"], "['B', 'D']", '["B", "D"]', {"value": ["B", "D"]}])
def test_choose_two_in_any_order(subject, correct):
    assert mark(subject, 2, correct, ["D", "B"]) == (True, '["D", "B"]', "['B', 'D']")
    assert not right(subject, 2, correct, ["B"])
    assert not right(subject, 2, correct, ["B", "C"])
    assert not right(subject, 2, correct, ["A", "B", "D"])


@pytest.mark.parametrize("correct, answer", [
    ("3.5", "3.50"), ("0.5", "1/2"), ("1/2", "2/4"), ("1.5", "1 1/2"), (".5", "0.5"),
    ("1000", "1,000"), ("1,000", "1000"), ("1 000", "1000"), ("-4", "\u22124"),
    ("$5", "5"), ("5", " 5 "), (7, "7"), ({"value": "7"}, "7.0"), ("3:45", "3:45"),
])
def test_equal_numbers(correct, answer):
    assert right(NUMERACY, 3, correct, answer)


@pytest.mark.parametrize("correct, answer", [
    ("3.5", "35"), ("4", "-4"), ("1/2", "1/0"), ("3:45", "345"), ("1000", "1,00"),
])
def test_different_numbers(correct, answer):
    assert not right(NUMERACY, 3, correct, answer)


def test_typed_words():
    assert right(NUMERACY, 4, "kilogram", " Kilogram ")
    assert right(NUMERACY, 4, "3 kg", "3kg")
    assert right(LANGUAGE_CONVENTIONS, 4, "don't", "don\u2019t")
    assert right(LANGUAGE_CONVENTIONS, 4, "well-known", "well-known")
    assert not right(LANGUAGE_CONVENTIONS, 4, "don't", "dont")
    assert not right(LANGUAGE_CONVENTIONS, 4, "ice cream", "icecream")


@both
def test_matching(subject):
    assert right(subject, 8, PAIRS, PAIRS[::-1])
    assert right(subject, 8, str(PAIRS), PAIRS)
    sent = {"pair-1-left": "metres", "pair-1-right": "length",
            "pair-2-left": "mass", "pair-2-right": "kilograms"}
    assert right(subject, 8, PAIRS, sent)
    assert not right(subject, 8, PAIRS, PAIRS[:1])


@both
def test_ordering_must_be_in_order(subject):
    order = ["ant", "pencil", "bus"]
    assert right(subject, 9, order, order)
    assert right(subject, 9, str(order), order)
    assert not right(subject, 9, order, ["bus", "ant", "pencil"])


@both
def test_calendar(subject):
    assert right(subject, 10, 8, "8")
    assert not right(subject, 10, "8", "9")


@both
@pytest.mark.parametrize("question_type", range(1, 11))
@pytest.mark.parametrize("blank", [None, "", " ", [], {}, "[]", {"pair-1-left": None}])
def test_blank_is_wrong_and_not_attempted(subject, question_type, blank):
    for correct in ("B", ["B"], PAIRS, None, []):
        is_correct, selected, _ = mark(subject, question_type, correct, blank, LETTERS)
        assert (is_correct, selected) == (False, None)


def test_page_is_told_how_many_to_choose_but_not_which():
    exam = [
        {"id": 1, "question_type": 2, "correct_answer": "['A', 'C', 'D']"},
        {"id": 2, "question_type": 1, "correct_answer": "A"},
        {"question_id": "r", "question_type": 2, "exam_bundle": {"correct_answer": ["A", "B"]}},
    ]
    page = [{"id": 1}, {"id": 2}, {"question_id": "r"}]
    assert marking.add_select_counts(page, exam) == [
        {"id": 1, "select_count": 3}, {"id": 2}, {"question_id": "r", "select_count": 2}]


# ---------------------------------------------------------------- Reading

def reading(question_type, correct=None, *blocks):
    bundle = {"question_blocks": list(blocks)}
    if correct is not None:
        bundle["correct_answer"] = correct
    return {"question_id": "q_1", "question_type": question_type, "exam_bundle": bundle}


def read(question, answer):
    return marking.mark_reading_answer(question, {"q_1": answer})[0]


EXTRACTS = reading(8, None, {
    "type": "extract_matching",
    "extracts": {"A": "a", "B": "b"},
    "questions": [{"correct": ["A"]}, {"correct": ["B"]}, {"correct": ["A"]}],
})


def test_reading_choices():
    assert read(reading(1, ["B"]), "B")
    assert not read(reading(1, ["B"]), "A")
    assert read(reading(2, ["A", "C", "D"]), ["D", "A", "C"])
    assert not read(reading(2, ["A", "C", "D"]), ["A", "C"])
    word = reading(7, None, {"type": "word_select", "correct_answers": ["wet"]})
    assert read(word, "wet") and not read(word, "skin")


def test_every_gap_and_every_true_or_false_must_be_right():
    gaps = reading(3, ["leap", "swim"])
    assert read(gaps, ["leap", "swim"])
    assert not read(gaps, ["swim", "leap"])
    assert not read(gaps, ["leap", ""])
    assert not read(gaps, "leap")
    assert read(reading(3, ["leap"]), "leap")

    rows = reading(5, ["True", "False", "True"])
    assert read(rows, ["True", "False", "True"])
    assert not read(rows, ["True", "True", "False"])
    assert not read(rows, [None, "True", "False"])


def test_extract_matches_do_not_depend_on_the_order_they_were_answered():
    sent = {"q_1_2": "A", "q_1_0": "A", "q_1_1": "B"}
    assert marking.mark_reading_answer(EXTRACTS, sent) == (
        True, "['A', 'B', 'A']", "['A', 'B', 'A']")

    is_correct, saved, _ = marking.mark_reading_answer(EXTRACTS, {"q_1_1": "B"})
    assert not is_correct
    assert marking.reading_review_answer(EXTRACTS, saved, is_correct) == {
        "answer": [None, "B", None], "is_correct": [False, True, False]}


def test_blank_reading_answers():
    for question in (reading(1, ["B"]), reading(3, ["a", "b"]), EXTRACTS):
        for blank in (None, "", ["", None]):
            assert marking.mark_reading_answer(question, {"q_1": blank})[:2] == (False, None)
    assert marking.mark_reading_answer(EXTRACTS, {})[:2] == (False, None)


def test_review_reads_words_with_an_apostrophe():
    saved = str(["don't", "swim"])
    question = reading(3, ["don't", "swim"])
    assert marking.reading_review_answer(question, saved, True) == {
        "answer": ["don't", "swim"], "is_correct": True}
