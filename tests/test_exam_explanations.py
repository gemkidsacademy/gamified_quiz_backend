"""What the AI tutor is told, for every question type in every exam."""
from unittest import mock

import pytest

from exam_explanations import build_messages, explain, passage_text

PICTURE = "https://storage.googleapis.com/x/%s.png"


def text(content):
    return {"type": "text", "content": content}


def prompt(question, passage=None, year="Year 5", program="naplan", subject="Numeracy", **kwargs):
    messages, _ = build_messages(
        {"program": program, "subject": subject, "question": question, "passage": passage},
        year, **kwargs)
    content = messages[0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


def pictures(question):
    content = build_messages({"question": question})[0][0]["content"]
    return [] if isinstance(content, str) else [p["image_url"]["url"] for p in content[1:]]


# (question, what the AI must be told is the answer, other words it must be told)
QUESTIONS = {
    "one answer": (
        {"question_type": 1, "question_blocks": [text("5+5?")],
         "options": {"A": "5", "B": "10"}, "correct_answer": "B"},
        "B: 10", ["5+5?", "A: 5"]),
    "several answers": (
        {"question_type": 2, "question_blocks": [text("Pick two")],
         "options": {"A": "dog", "B": "run", "C": "cat"}, "correct_answer": "['A', 'C']"},
        "A: dog, C: cat", ["B: run"]),
    "typed number": (
        {"question_type": 3, "question_blocks": [text("Half of 7?")], "correct_answer": "3.5"},
        "3.5", ["Half of 7?"]),
    "typed word": (
        {"question_type": 4, "question_blocks": [text("Unit of mass")], "correct_answer": "kilogram"},
        "kilogram", ["Unit of mass"]),
    "drop-down": (
        {"question_type": 5, "question_blocks": [text("She {{dropdown}} home.")],
         "options": {"A": "go", "B": "goes"}, "correct_answer": "B"},
        "B: goes", ["She ____ home."]),
    "picture options": (
        {"question_type": 6, "question_text": "Which picture?", "question_blocks": [],
         "options": {"A": PICTURE % "a", "B": PICTURE % "b"}, "correct_answer": {"value": "B"}},
        "B: [Picture 2]", ["Which picture?", "A: [Picture 1]"]),
    "click the word": (
        {"question_type": 7, "question_blocks": [
            text("Click the verb"),
            {"type": "word-selection", "sentence": "The dog barks.", "selectable_words": ["dog"]}],
         "correct_answer": "barks"},
        "barks", ["Click the verb", "The dog barks."]),
    "matching left to right": (
        {"question_type": 8, "question_blocks": [{
            "type": "matching",
            "left_items": [{"id": "mass", "text": "Mass"}],
            "right_items": [{"id": "kg", "text": "Kilograms"}, {"id": "m", "text": "Metres"}]}],
         "correct_answer": [{"left": "mass", "right": "kg"}]},
        "Mass with Kilograms", ["Match each of: Mass", "Kilograms, Metres"]),
    "matching pairs": (
        {"question_type": 8, "question_blocks": [{
            "type": "matching", "items": [{"id": "mia", "text": "Mia"}, {"id": "zoe", "text": "Zoe"}]}],
         "correct_answer": [{"left": "mia", "right": "zoe"}]},
        "Mia with Zoe", ["Make pairs from: Mia, Zoe"]),
    "ordering": (
        {"question_type": 9, "question_blocks": [{
            "type": "ordering", "order_direction": "SHORTEST_TO_LONGEST",
            "items": [{"id": "big_bus", "image": PICTURE % "bus"}, {"id": "ant", "image": PICTURE % "ant"}]}],
         "correct_answer": ["ant", "big_bus"]},
        "ant, then big bus", ["shortest to longest", "big bus [Picture 1], ant [Picture 2]"]),
    "calendar": (
        {"question_type": 10, "question_blocks": [{
            "type": "calendar", "month": "February", "year": 2027, "start_day": "Monday",
            "days_in_month": 28}], "correct_answer": "22"},
        "the 22nd of February", ["1st is a Monday"]),
    "reading fill the gaps": (
        {"question_type": 3, "question_blocks": [{
            "type": "gap_fill", "content": "Frogs [BLANK] and [BLANK].", "word_bank": ["leap", "swim"]}],
         "correct_answer": ["leap", "swim"]},
        "Gap 1: leap; Gap 2: swim", ["Frogs ____ and ____.", "leap, swim"]),
    "reading true or false": (
        {"question_type": 5, "question_blocks": [{
            "type": "true_false", "statements": ["Frogs leap", "Frogs fly"]}],
         "correct_answer": ["True", "False"]},
        "Statement 1 is True; Statement 2 is False", ["Statement 2: Frogs fly"]),
    "reading one gap": (
        {"question_type": 6, "question_blocks": [{
            "type": "single_gap", "content": "Frogs [BLANK].", "options": {"A": "jump", "B": "fly"}}],
         "correct_answer": ["A"]},
        "A: jump", ["Frogs ____.", "B: fly"]),
    "reading click the word": (
        {"question_type": 7, "question_blocks": [{
            "type": "word_select", "text": "The skin is wet.", "correct_answers": ["wet"]}],
         "correct_answer": None},
        "wet", ["The skin is wet."]),
    "maths options in a list": (
        {"blocks": [text("How many?")], "options": ["A) 5", "B) shape.png"], "correct_answer": "B"},
        "B: [Picture 1]", ["How many?", "A: 5"]),
}


@pytest.mark.parametrize("name", QUESTIONS)
def test_the_question_and_answer_are_sent_in_words(name):
    question, answer, words = QUESTIONS[name]
    sent = prompt(question)
    assert f"Correct answer: {answer}\n" in sent
    for part in words:
        assert part in sent
    assert "[BLANK]" not in sent and "{{" not in sent and "'left'" not in sent


def test_pictures_are_sent_with_the_question():
    question = {"blocks": [text("Look"), {"type": "image", "src": PICTURE % "graph"}],
                "options": ["A) one.png", "B) 5"], "correct_answer": "A"}
    assert pictures(question) == [
        PICTURE % "graph", "https://storage.googleapis.com/exammoduleimages/one.png"]


@pytest.mark.parametrize("program, subject, words", [
    ("selective", "Thinking Skills", "NSW Selective High School Placement Test"),
    ("oc", "Reading", "NSW Opportunity Class Placement Test"),
    ("naplan", "Language Conventions", "NAPLAN"),
])
def test_the_real_exam_subject_and_year_are_named(program, subject, words):
    sent = prompt({"question_text": "Q"}, program=program, subject=subject, year="Year 3")
    assert f"{subject} questions in " in sent and words in sent and "a Year 3 student" in sent
    assert prompt({"question_text": "Q"}, year=None).count("primary school student") == 1


@pytest.mark.parametrize("passage", [
    "Frogs leap.",
    {"title": "T", "content": "Frogs leap."},
    {"paragraphs": {"1": "Frogs leap."}},
    {"extracts": {"A": "Frogs leap."}},
    {"extracts": [{"label": "A", "title": "T", "content": "Frogs leap."}]},
    {"type": "reading", "extracts": [{"extract_id": "A", "content": "Frogs leap."}]},
    [{"content": "Frogs leap."}],
])
def test_a_passage_is_sent_in_any_shape(passage):
    assert "Frogs leap." in passage_text(passage)
    assert "Where to look in the passage" in prompt({"question_text": "Q"}, passage)


def test_extracts_keep_the_letters_the_options_use():
    extracts = [{"content": "one"}, {"content": "two"}]
    assert passage_text({"extracts": extracts}) == "Extract A\none\n\nExtract B\ntwo"


@pytest.mark.parametrize("question", [None, {}, {"blocks": None, "options": None}])
def test_an_empty_question_does_not_fail(question):
    assert "(not available)" in prompt(question)


def reply(content):
    return mock.Mock(choices=[mock.Mock(message=mock.Mock(content=content))])


def test_a_picture_the_ai_cannot_open_does_not_stop_the_explanation():
    client = mock.Mock()
    create = client.chat.completions.create
    create.side_effect = [RuntimeError("bad image"), reply("Because.")]
    question = QUESTIONS["picture options"][0]
    assert explain(client, {"question": question}) == "Because."
    assert "You cannot see the pictures" in create.call_args.kwargs["messages"][0]["content"]


def test_an_empty_reply_is_a_failure():
    client = mock.Mock()
    client.chat.completions.create.return_value = reply(" ")
    with pytest.raises(ValueError):
        explain(client, {"question": {"question_text": "Q"}})
