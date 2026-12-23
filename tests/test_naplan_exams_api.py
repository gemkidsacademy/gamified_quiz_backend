"""Sitting, marking, reviewing and reporting NAPLAN exams through the real app.

Needs TEST_DATABASE_URL, like test_center_dates_api.py, which it shares its
fixtures with.
"""
import pytest

from test_center_dates_api import client, db, get, main  # noqa: F401

STUDENT = "SYD_naplan"
PAIRS = [{"left": "mass", "right": "kilograms"}, {"left": "length", "right": "metres"}]


def text(content):
    return {"type": "text", "content": content}


# (question type, options, correct answer as saved, right answer, wrong answer)
NUMERACY = [
    (1, {"A": "5", "B": "10"}, "B", "B", "A"),
    (2, {"A": "1", "B": "2", "C": "3", "D": "4"}, "['A', 'B', 'D']", ["D", "A", "B"], ["A", "B"]),
    (3, None, "3.5", "3.50", "35"),
    (4, None, "kilogram", "Kilogram", "gram"),
    (5, {"A": "two", "B": "three"}, "B", "three", "two"),
    (6, {"A": "a.png", "B": "b.png"}, {"value": "B"}, "B", "A"),
    (8, None, PAIRS, PAIRS[::-1], PAIRS[:1]),
    (9, None, ["ant", "pencil", "bus"], ["ant", "pencil", "bus"], ["bus", "ant", "pencil"]),
    (10, None, "8", "8", "9"),
]
LANGUAGE = [
    (1, {"A": "an", "B": "a"}, "B", "a", "an"),
    (2, {"A": "dog", "B": "run", "C": "cat"}, "['A', 'C']", ["C", "A"], ["A", "B"]),
    (4, None, "don't", "don't", "do"),
    (5, {"A": "go", "B": "goes"}, "B", "goes", "go"),
    (7, None, "a", "a", "dog"),
    (8, None, PAIRS, PAIRS, PAIRS[:1]),
    (9, None, ["ant", "pencil", "bus"], ["ant", "pencil", "bus"], ["bus", "ant", "pencil"]),
    (10, None, "8", "8", "9"),
]
READING = [
    (1, {"options": {"A": "x", "B": "y"}, "correct_answer": ["B"]}, "B", "A"),
    (2, {"options": {"A": "w", "B": "x", "C": "y", "D": "z"}, "correct_answer": ["A", "C", "D"]},
     ["D", "C", "A"], ["A", "C"]),
    (3, {"correct_answer": ["leap", "swim"]}, ["leap", "swim"], ["swim", "leap"]),
    (5, {"correct_answer": ["True", "False"]}, ["True", "False"], ["False", "True"]),
    (7, {"question_blocks": [{"type": "word_select", "correct_answers": ["wet"]}]}, "wet", "dry"),
    # Answered from the last match to the first, as a student can.
    (8, {"question_blocks": [{"type": "extract_matching", "extracts": {"A": "a", "B": "b"},
                              "questions": [{"question": "Rain?", "correct": ["A"]},
                                            {"question": "Sun?", "correct": ["B"]}]}]},
     {"1": "B", "0": "A"}, {"1": "A", "0": "A"}),
]

EXAMS = {
    "numeracy": (NUMERACY, "ExamNaplanNumeracy", "start-exam/naplan-numeracy",
                 "finish-exam/naplan-numeracy", "naplan-numeracy"),
    "numeracy homework": (NUMERACY, "ExamNaplanNumeracyHomework",
                          "start-homework-exam/naplan-numeracy",
                          "finish-homework-exam/naplan-numeracy", "naplan-numeracy-homework"),
    "language": (LANGUAGE, "ExamNaplanLanguageConventions",
                 "start-exam/naplan-language-conventions",
                 "finish-exam/naplan-language-conventions", "naplan-language-conventions"),
    "language homework": (LANGUAGE, "ExamNaplanLanguageConventionsHomework",
                          "start-homework/naplan-language-conventions",
                          "finish-homework-exam/naplan-language-conventions",
                          "naplan-language-conventions-homework"),
    "reading": (READING, "ExamNaplanReading", "start-exam/naplan-reading",
                "finish-exam/naplan-reading", "naplan-reading"),
    "reading homework": (READING, "ExamNaplanReadingHomework",
                         "start-homework-exam/naplan-reading",
                         "finish-homework-exam/naplan-reading", "naplan-reading-homework"),
}
each_exam = pytest.mark.parametrize("exam", EXAMS)


@pytest.fixture(autouse=True)
def reading_year(main):
    # The exam never fills this column in, so it can't be required on the server.
    with main.engine.begin() as connection:
        connection.execute(main.text(
            "ALTER TABLE student_exam_response_naplan_reading ALTER COLUMN year DROP NOT NULL"))


def saved_questions(exam):
    rows = EXAMS[exam][0]
    if rows is READING:
        return [{"question_id": f"q-{i}", "passage_id": "p", "topic": f"type {row[0]}",
                 "question_type": row[0], "exam_bundle": {"question_blocks": [], **row[1]}}
                for i, row in enumerate(rows, 1)]
    return [{"id": i, "topic": f"type {row[0]}", "difficulty": "easy", "question_type": row[0],
             "question_blocks": [text(f"Question {i}")], "options": row[1],
             "correct_answer": row[2]}
            for i, row in enumerate(rows, 1)]


def sit(main, db, client, exam, answers):
    """answers: "right", "wrong" or "blank". Returns (questions, finish, review, report)."""
    rows, model, start, finish, name = EXAMS[exam]
    subject = {"n": "numeracy", "l": "language conventions", "r": "reading"}[exam[0]]
    row = getattr(main, model)(class_name="naplan", year=5, center_code="SYD", subject=subject,
                               difficulty="easy", questions=saved_questions(exam))
    db.add(row)
    db.commit()

    started = client.post(f"/api/student/{start}", json={"student_id": STUDENT})
    assert started.status_code == 200, started.text
    questions = started.json()["questions"]

    sent = {}
    for question, row_ in zip(questions, rows):
        if answers == "blank":
            continue
        qid = str(question.get("question_id") or question["id"])
        answer = row_[-2] if answers == "right" else row_[-1]
        if rows is READING and row_[0] == 8:
            sent.update({f"{qid}_{i}": value for i, value in answer.items()})
        else:
            sent[qid] = answer

    done = client.post(f"/api/student/{finish}", json={"student_id": STUDENT, "answers": sent})
    assert done.status_code == 200, done.text
    who = {"student_id": STUDENT, "exam_id": row.id}
    return (questions, done.json(),
            get(client, f"/api/student/exam-review/{name}", **who),
            get(client, f"/api/student/exam-report/{name}", **who)["overall"])


def review_marks(review):
    """True or False for each question, from the review."""
    marks = []
    for q in review["questions"]:
        mark = q.get("is_correct")
        if mark is None:
            mark = review["student_answers"][str(q["question_id"])]["is_correct"]
        marks.append(all(mark) if isinstance(mark, list) else mark)
    return marks


@each_exam
def test_every_question_type_answered_correctly(main, db, client, exam):
    total = len(EXAMS[exam][0])
    questions, finish, review, report = sit(main, db, client, exam, "right")

    assert review_marks(review) == [True] * total
    assert finish["accuracy_percent"] == 100
    assert (report["correct"], report["attempted"], report["not_attempted"]) == (total, total, 0)
    assert [q["select_count"] for q in questions if q["question_type"] == 2] == [
        2 if exam.startswith("language") else 3]


@each_exam
def test_every_question_type_answered_wrongly(main, db, client, exam):
    total = len(EXAMS[exam][0])
    _, finish, review, report = sit(main, db, client, exam, "wrong")

    assert not any(review_marks(review))
    assert finish["accuracy_percent"] == 0
    assert (report["correct"], report["incorrect"], report["not_attempted"]) == (0, total, 0)


@each_exam
def test_blank_questions_are_not_attempted(main, db, client, exam):
    total = len(EXAMS[exam][0])
    _, _, review, report = sit(main, db, client, exam, "blank")

    assert not any(review_marks(review))
    assert (report["correct"], report["attempted"], report["not_attempted"]) == (0, 0, total)


CLASS_REPORTS = {
    "numeracy homework": "Numeracy",
    "language homework": "LanguageConventions",
    "reading homework": "Reading",
}


@pytest.mark.parametrize("answers", ["right", "wrong", "blank"])
@pytest.mark.parametrize("exam", CLASS_REPORTS)
def test_homework_in_the_class_report(main, db, client, exam, answers):
    total = len(EXAMS[exam][0])
    sit(main, db, client, exam, answers)

    report = db.query(
        getattr(main, f"AdminHomeworkExamReportsNaplan{CLASS_REPORTS[exam]}")).one()
    assert (report.correct, report.wrong, report.not_attempted) == {
        "right": (total, 0, 0), "wrong": (0, total, 0), "blank": (0, 0, total)}[answers]
    assert report.attempted == total - report.not_attempted
    assert report.score_percent == (100 if answers == "right" else 0)

    rows = db.query(
        getattr(main, f"AdminHomeworkExamResponseNaplan{CLASS_REPORTS[exam]}")).all()
    assert all(row.attempt_completed_at for row in rows)


@pytest.mark.parametrize("exam", ["numeracy", "numeracy homework", "language", "language homework"])
def test_review_shows_the_right_answer_and_the_students(main, db, client, exam):
    _, _, review, _ = sit(main, db, client, exam, "wrong")
    answers = review["student_answers"]
    for q in review["questions"]:
        assert q["correct_answer"] not in (None, "", "None"), q["question_type"]
        assert answers[str(q["id"])] not in (None, "", []), q["question_type"]
    pairs = next(q for q in review["questions"] if q["question_type"] == 8)
    assert pairs["correct_answer"] == PAIRS


@pytest.mark.parametrize("exam", ["reading", "reading homework"])
def test_extract_review_keeps_each_match_in_its_place(main, db, client, exam):
    _, _, review, _ = sit(main, db, client, exam, "wrong")
    extract = next(q for q in review["questions"] if q["question_type"] == 8)
    assert review["student_answers"][extract["question_id"]] == {
        "answer": ["A", "A"], "is_correct": [True, False]}
