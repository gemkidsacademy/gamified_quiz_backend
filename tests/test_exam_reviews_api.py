"""Opening reviews and reports, and asking for AI explanations, through the real app.

Needs TEST_DATABASE_URL, like test_center_dates_api.py, which it shares its
fixtures with.
"""
from unittest import mock

import pytest

from test_center_dates_api import client, db, get, main  # noqa: F401
from test_exam_explanations import reply
from test_naplan_exams_api import EXAMS, reading_year, sit  # noqa: F401

SELECTIVE = "SYD_selective"
QUESTIONS = [
    {"q_id": i, "topic": "Algebra", "correct": answer,
     "question_blocks": [{"type": "text", "content": f"Question {i}?"}],
     "options": ["A) 5", "B) 10", "C) 15", "D) 20", "E) 25"]}
    for i, answer in enumerate("BCA", 1)
]


def maths_homework(main, db, client, answers):
    db.add(main.HomeworkExamMathematicalReasoning(
        class_name="selective", subject="mathematical_reasoning", class_year="5",
        center_code="SYD", questions=QUESTIONS))
    db.commit()
    url = "/api/student/{}"
    started = client.post(url.format("start-homework-mr"), json={"student_id": SELECTIVE})
    assert started.status_code == 200, started.text
    done = client.post(url.format("finish-homework-math-reasoning"),
                       json={"student_id": SELECTIVE, "answers": answers})
    assert done.status_code == 200, done.text
    return {"student_id": SELECTIVE,
            "exam_id": db.query(main.HomeworkExamMathematicalReasoning).one().id}


def test_selective_maths_homework_with_nothing_answered_has_a_report(main, db, client):
    homework = maths_homework(main, db, client, {})
    report = get(client, "/api/student/homework-report/mathematical-reasoning", **homework)
    assert report["overall"]["correct"] == 0
    assert report["overall"]["not_attempted"] == 3
    assert report["overall"]["score_percent"] == 0


def test_selective_maths_homework_review_opens(main, db, client):
    homework = maths_homework(main, db, client, {"1": "B"})
    base = "/api/student/homework-review/mathematical-reasoning"
    review = get(client, base, **homework)
    assert len(review["questions"]) == 3
    # Another student's attempt still can't be opened.
    other = client.get(base, params={**homework, "student_id": "DAL_selective"})
    assert other.status_code == 404


def test_selective_reading_homework_report_opens(main, db, client):
    student = db.query(main.Student).filter_by(student_id=SELECTIVE).one()
    exam = main.GeneratedHomeworkReading(
        class_name="selective", class_year="5", center_code="SYD",
        subject="reading_comprehension", difficulty="mixed", total_questions=1, exam_json={})
    db.add(exam)
    db.flush()
    session = main.StudentHomeworkReading(
        student_id=student.id, exam_id=exam.id, finished=False, report_json={"overall": {"score": 7}})
    db.add(session)
    db.commit()

    url = "/api/student/homework-report-by-session"
    assert client.get(url, params={"session_id": session.id}).status_code == 400
    session.finished = True
    db.commit()
    assert get(client, url, session_id=session.id) == {"overall": {"score": 7}}
    assert client.get(url, params={"session_id": 999}).status_code == 404


def test_naplan_reading_opens_the_chosen_exam(main, db, client):
    first = sit(main, db, client, "reading", "right")
    older = db.query(main.StudentExamNaplanReading).one().exam_id
    db.query(main.ExamNaplanReading).update({"questions": []})
    latest = main.ExamNaplanReading(
        class_name="naplan", year=5, center_code="SYD", subject="reading",
        difficulty="easy", questions=[])
    db.add(latest)
    db.flush()
    student = db.query(main.Student).filter_by(student_id="SYD_naplan").one()
    now = main.datetime.now(main.timezone.utc)
    db.add(main.StudentExamNaplanReading(
        student_id=student.id, exam_id=latest.id, year=5,
        started_at=now, completed_at=now, duration_minutes=40))
    db.commit()

    url = "/api/student/exam-review/naplan-reading"
    chosen = get(client, url, student_id="SYD_naplan", exam_id=older)
    assert len(chosen["student_answers"]) == len(first[2]["student_answers"]) > 0
    newest = client.get(url, params={"student_id": "SYD_naplan", "exam_id": latest.id})
    assert not (newest.json().get("student_answers") if newest.status_code == 200 else None)


@pytest.fixture
def ai(main):
    with mock.patch.object(main, "client") as fake:
        create = fake.chat.completions.create
        create.return_value = reply("Because.")
        yield create


def told(ai):
    content = ai.call_args.kwargs["messages"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


@pytest.mark.parametrize("exam", ["numeracy", "language", "reading"])
def test_every_naplan_review_question_can_be_explained(main, db, client, ai, exam):
    for question in sit(main, db, client, exam, "wrong")[2]["questions"]:
        response = client.post("/api/ai/explain-question", json={
            "student_id": "SYD_naplan", "program": "naplan", "subject": exam,
            "question": question.get("exam_bundle") or question})
        assert response.status_code == 200, response.text
        assert response.json() == {"explanation": "Because."}
        assert "NAPLAN" in told(ai) and "a Year 5 student" in told(ai)


def test_a_failed_explanation_says_so(client, db, ai):
    ai.side_effect = RuntimeError("down")
    response = client.post("/api/ai/explain-question", json={"question": {"question_text": "Q"}})
    assert response.status_code == 502
    assert "try again" in response.json()["detail"]
    assert "down" not in response.text


@pytest.mark.parametrize("url, body", [
    ("TS", {"question": [{"type": "text", "content": "Why?"}], "options": ["A) 5"],
            "correct_answer": ["A"]}),
    ("selective-reading", {"question_text": "Why?", "options": {"A": "x"}, "correct_answer": "A",
                           "passage": {"extracts": [{"content": "x"}]}}),
    ("naplan-reading", {"question_text": "Why?", "options": None, "correct_answer": None}),
])
def test_pages_opened_before_the_update_still_get_explanations(client, db, ai, url, body):
    response = client.post(f"/api/ai/explain-question-{url}", json=body)
    assert response.json() == {"explanation": "Because."}
    assert "Why?" in told(ai)
