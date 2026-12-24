"""Starting and handing in every multiple choice and Reading exam through the
real app: no answers are sent to the student, and the first result stands.

Needs TEST_DATABASE_URL, like test_center_dates_api.py, which it shares its
fixtures with.
"""
import json
import re

import pytest

from test_center_dates_api import client, db, main  # noqa: F401
from test_exam_results_api import readiness, view_readiness
from test_naplan_exams_api import EXAMS, STUDENT, reading_year, saved_questions  # noqa: F401

CHOICES = [
    {"q_id": i, "topic": topic, "correct": "B", "correct_answer": "B",
     "blocks": [{"type": "text", "content": f"Question {i}?"}],
     "options": {"A": "one", "B": "two", "C": "three", "D": "four"}}
    for i, topic in enumerate(("Logic", "Logic", "Patterns"), 1)
]
SECTIONS = [
    {"section_id": f"s_{kind}", "question_type": kind, "topic": kind,
     "answer_options": {"A": "one", "B": "two"},
     "reading_material": {"title": "T", "content": "Words."},
     "questions": [{"question_id": f"{kind}_Q1", "question_number": 1,
                    "question_text": "Q1", "correct_answer": "B"}]}
    for kind in ("main_idea", "literary_analysis", "dropdown_cloze", "extract_matching")
]

# program: (exam table, start address, finish address)
CHOICE_EXAMS = {
    "selective thinking": ("Exam", "start-exam-thinkingskills", "finish-exam/thinking-skills"),
    "selective thinking homework": (
        "HomeWorkExam", "start-homework-thinkingskills", "finish-homework-thinkingskills"),
    "selective maths": ("Exam", "start-exam", "finish-exam"),
    "selective maths homework": (
        "HomeworkExamMathematicalReasoning", "start-homework-mr", "finish-homework-math-reasoning"),
    "oc thinking": ("Exam", "start-exam-oc-thinking-skills", "finish-exam/oc-thinking-skills"),
    "oc thinking homework": (
        "HomeworkExamOCThinkingSkills", "start-homework-oc-thinking-skills",
        "submit-homework-oc-thinking-skills"),
    "oc maths": ("Exam", "start-exam-oc-mathematical-reasoning",
                 "finish-exam-oc-mathematical-reasoning"),
    "oc maths homework": (
        "HomeworkExamOCMathematicalReasoning", "start-homework-oc-mathematical-reasoning",
        "finish-homework-oc-mathematical-reasoning"),
}
READING_EXAMS = {
    "selective": ("GeneratedExamReading", "/api/exams/start-reading",
                  "/api/exams/reading-content", "/api/exams/submit-reading"),
    "selective homework": ("GeneratedHomeworkReading", "/api/student/start-homework-reading",
                           "/api/student/homework-reading-content",
                           "/api/student/submit-homework-reading"),
    "oc": ("GeneratedExamReading", "/api/exams/start-oc-reading",
           "/api/exams/reading-content", "/api/exams/submit-oc-reading"),
    "oc homework": ("GeneratedHomeworkReading", "/api/exams/start-oc-reading-homework",
                    "/api/exams/reading-content-homework",
                    "/api/exams/submit-oc-reading-homework"),
}


@pytest.fixture(autouse=True)
def tables_as_on_the_server(main):
    """The tables made from the models are stricter than the server's."""
    with main.engine.begin() as connection:
        for table in ("student_exam_results_thinking_skills",
                      "student_exam_results_mathematical_reasoning"):
            names = connection.execute(main.text(
                "SELECT conname FROM pg_constraint WHERE contype = 'f' "
                f"AND conrelid = '{table}'::regclass")).scalars().all()
            for name in names:
                connection.execute(main.text(f'ALTER TABLE {table} DROP CONSTRAINT "{name}"'))
        connection.execute(main.text(
            "ALTER TABLE homework_exam_oc_mr ALTER COLUMN class_year TYPE integer "
            "USING class_year::integer"))
        index = "ix_student_exam_report_reading_session_id"
        connection.execute(main.text(f"DROP INDEX IF EXISTS {index}"))
        connection.execute(main.text(
            f"CREATE INDEX {index} ON student_exam_report_reading (session_id)"))


def post(client, url, body):
    response = client.post(url, json=body)
    assert response.status_code == 200, f"{url}: {response.text}"
    return response.json()


def assert_no_answers(sent):
    assert not re.search(r'"correct', json.dumps(sent)), "the answer key was sent"


def everything_saved(main, db):
    db.expire_all()
    return {table.name: sorted(map(str, db.execute(table.select()).fetchall()))
            for table in main.Base.metadata.sorted_tables}


def hand_in_twice(main, db, client, url, body, second_answers):
    """The reply to the second try, after checking that it changed nothing."""
    post(client, url, body)
    before = everything_saved(main, db)
    again = post(client, url, {**body, "answers": second_answers})
    assert everything_saved(main, db) == before
    return again


def start_choice_exam(main, db, client, exam):
    model, start, finish = CHOICE_EXAMS[exam]
    program = exam.split()[0]
    subject = "thinking_skills" if "thinking" in exam else "mathematical_reasoning"
    row = {"class_name": program, "subject": subject, "class_year": 5, "center_code": "SYD",
           "questions": CHOICES}
    if model == "HomeworkExamOCThinkingSkills":
        row["difficulty"] = "easy"
    db.add(getattr(main, model)(**row))
    db.commit()
    student = f"SYD_{program}"
    started = post(client, f"/api/student/{start}", {"student_id": student})
    assert len(started["questions"]) == len(CHOICES)
    return started, f"/api/student/{finish}", {
        "student_id": student, "exam_attempt_id": started.get("exam_attempt_id"),
        "answers": {"1": "B", "2": "B", "3": "B"}}


@pytest.mark.parametrize("exam", CHOICE_EXAMS)
def test_choice_exams_hide_answers_and_keep_the_first_result(main, db, client, exam):
    started, url, body = start_choice_exam(main, db, client, exam)
    assert_no_answers(started)
    again = hand_in_twice(main, db, client, url, body, {"1": "C"})
    if exam.startswith("oc maths"):
        assert again["attempt_id"], "the page opens the report with this"


@pytest.mark.parametrize("exam", EXAMS)
def test_naplan_exams_hide_answers_and_keep_the_first_result(main, db, client, exam):
    _, model, start, finish, _ = EXAMS[exam]
    subject = {"n": "numeracy", "l": "language conventions", "r": "reading"}[exam[0]]
    db.add(getattr(main, model)(
        class_name="naplan", year=5, center_code="SYD", subject=subject,
        difficulty="easy", questions=saved_questions(exam)))
    db.commit()

    url = f"/api/student/{finish}"
    nothing_open = client.post(url, json={"student_id": STUDENT, "answers": {}})
    assert nothing_open.status_code >= 400

    # The second reply is what a student gets who refreshes the page.
    for _ in range(2):
        assert_no_answers(post(client, f"/api/student/{start}", {"student_id": STUDENT}))
    hand_in_twice(main, db, client, url, {"student_id": STUDENT, "answers": {}}, {"1": "B"})


@pytest.mark.parametrize("exam", READING_EXAMS)
def test_reading_hides_answers_and_names_every_skill(main, db, client, exam):
    model, start, content, finish = READING_EXAMS[exam]
    program = exam.split()[0]
    db.add(getattr(main, model)(
        class_name=program, class_year="5", center_code="SYD",
        subject="reading_comprehension", difficulty="mixed", total_questions=len(SECTIONS),
        exam_json={"sections": SECTIONS}))
    db.commit()
    started = post(client, start, {"student_id": f"SYD_{program}"})
    paper = client.get(f"{content}/{started['exam_id']}")
    assert paper.status_code == 200, paper.text
    assert len(paper.json()["exam_json"]["sections"]) == len(SECTIONS)
    assert_no_answers(paper.json())

    body = {"session_id": started["attempt_id"], "answers": {"literary_analysis_Q1": "B"}}
    report = post(client, finish, body)["report"]
    topics = {row["topic"]: row for row in report["topics"]}
    assert set(topics) == {"main_idea", "literary_analysis", "dropdown_cloze", "extract_matching"}
    assert topics["literary_analysis"]["correct"] == 1
    before = everything_saved(main, db)
    post(client, finish, {**body, "answers": {}})
    assert everything_saved(main, db) == before


def test_oc_thinking_homework_report_counts_every_answer(main, db, client):
    _, url, body = start_choice_exam(main, db, client, "oc thinking homework")
    post(client, url, body)
    response = client.get("/api/student/homework-report/oc-thinking-skills",
                          params={"student_id": body["student_id"]})
    assert response.status_code == 200, response.text
    overall = response.json()["overall"]
    assert (overall["attempted"], overall["correct"]) == (3, 3)


def test_oc_thinking_homework_leaves_exam_reports_alone(main, db, client):
    """An exam attempt can have the same number as a homework attempt."""
    _, url, body = start_choice_exam(main, db, client, "oc thinking")
    post(client, url, body)
    exam_reports = everything_saved(main, db)["admin_exam_reports"]
    _, url, body = start_choice_exam(main, db, client, "oc thinking homework")
    post(client, url, body)
    assert everything_saved(main, db)["admin_exam_reports"] == exam_reports


def test_viewing_readiness_again_saves_no_second_copy(main, db, client):
    first = readiness(main, db, client, writing=20)
    saved = db.query(main.AdminOverallSelectiveReport)
    assert view_readiness(main, client)["overall_percent"] == first["overall_percent"]
    db.expire_all()
    assert saved.count() == 1

    # A changed mark is a new result.
    db.query(main.AdminExamReport).filter_by(exam_type="writing").update({"overall_score": 10})
    db.commit()
    view_readiness(main, client)
    db.expire_all()
    assert saved.count() == 2
