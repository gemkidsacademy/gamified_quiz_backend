"""Score and Accuracy mean the same in every exam and homework report.

Score is the student's marks, out of all the questions. Accuracy is out of
the questions the student attempted. Every test hands in five questions with
two right, one wrong and two blank: Score 40%, Accuracy 66.67%.

Needs TEST_DATABASE_URL, like test_center_dates_api.py, which it shares its
fixtures with.
"""
import pytest

import test_exam_submission_api as submission
from test_center_dates_api import client, db, main  # noqa: F401
from test_exam_submission_api import (  # noqa: F401
    READING_EXAMS, post, start_choice_exam, tables_as_on_the_server)
from test_naplan_exams_api import EXAMS, STUDENT, reading_year  # noqa: F401

SCORE, ACCURACY = 40, 66.67
RIGHT, WRONG = "B", "A"
CHOICES = [{**submission.CHOICES[0], "q_id": i} for i in range(1, 6)]
ANSWERS = {"1": RIGHT, "2": RIGHT, "3": WRONG}

# homework or exam: (address of the student's report, name in the staff reports)
CHOICE_REPORTS = {
    "selective thinking": ("exam-report/thinking-skills", "thinking_skills"),
    "selective thinking homework": ("homework-report/thinking-skills", "thinking_skills"),
    "selective maths": ("exam-report/mathematical-reasoning", "mathematical_reasoning"),
    "selective maths homework": (
        "homework-report/mathematical-reasoning", "mathematical_reasoning"),
    "oc thinking": ("exam-report/oc-thinking-skills", "oc_thinking_skills"),
    "oc thinking homework": ("homework-report/oc-thinking-skills", "thinking_skills"),
    "oc maths": ("exam-report/oc-mathematical-reasoning", "oc_mathematical_reasoning"),
    "oc maths homework": ("homework-report/oc-mathematical-reasoning", "mathematical_reasoning"),
}
READING_NAMES = {"selective": "reading", "oc": "oc_reading"}
NAPLAN_NAMES = {
    "numeracy": "naplan_numeracy", "language": "naplan_language_conventions",
    "reading": "naplan_reading", "numeracy homework": "numeracy",
    "language homework": "language_conventions", "reading homework": "reading",
}


def get(client, url, **params):
    response = client.get(url, params=params)
    assert response.status_code == 200, f"{url}: {response.text}"
    return response.json()


def assert_counts(row):
    total = row.get("total_questions", row.get("total"))
    assert (total, row["attempted"], row["correct"], row["incorrect"]) == (5, 3, 2, 1)


def hand_in_choices(main, db, client, monkeypatch, exam):
    """Returns the student, the exam's number and the student's own report."""
    monkeypatch.setattr(submission, "CHOICES", CHOICES)
    _, url, body = start_choice_exam(main, db, client, exam)
    post(client, url, {**body, "answers": ANSWERS})
    number = db.query(getattr(main, submission.CHOICE_EXAMS[exam][0])).one().id
    report = get(client, f"/api/student/{CHOICE_REPORTS[exam][0]}",
                 student_id=body["student_id"], exam_id=number)
    return body["student_id"], number, report


def hand_in_reading(main, db, client, exam):
    model, start, _, finish = READING_EXAMS[exam]
    program = exam.split()[0]
    section = {**submission.SECTIONS[0], "questions": [
        {"question_id": f"q{i}", "question_number": i, "question_text": "Q", "correct_answer": RIGHT}
        for i in range(1, 6)]}
    row = getattr(main, model)(
        class_name=program, class_year="5", center_code="SYD", subject="reading_comprehension",
        difficulty="mixed", total_questions=5, exam_json={"sections": [section]})
    db.add(row)
    db.commit()
    student = f"SYD_{program}"
    started = post(client, start, {"student_id": student})
    report = post(client, finish, {
        "session_id": started["attempt_id"],
        "answers": {f"q{number}": answer for number, answer in ANSWERS.items()}})["report"]
    return student, row.id, report


def hand_in_naplan(main, db, client, exam):
    _, model, start, finish, name = EXAMS[exam]
    options = {"A": "one", "B": "two"}
    if exam.startswith("reading"):
        questions = [{"question_id": f"q-{i}", "passage_id": "p", "topic": "Logic",
                      "question_type": 1, "exam_bundle": {
                          "question_blocks": [], "options": options, "correct_answer": [RIGHT]}}
                     for i in range(1, 6)]
    else:
        questions = [{"id": i, "topic": "Logic", "difficulty": "easy", "question_type": 1,
                      "question_blocks": [], "options": options, "correct_answer": RIGHT}
                     for i in range(1, 6)]
    subject = {"n": "numeracy", "l": "language conventions", "r": "reading"}[exam[0]]
    row = getattr(main, model)(class_name="naplan", year=5, center_code="SYD", subject=subject,
                               difficulty="easy", questions=questions)
    db.add(row)
    db.commit()
    sent = post(client, f"/api/student/{start}", {"student_id": STUDENT})["questions"]
    keys = [str(q.get("question_id") or q["id"]) for q in sent]
    answers = dict(zip(keys, ("two", "two", "one") if exam.startswith("language")
                       else (RIGHT, RIGHT, WRONG)))
    post(client, f"/api/student/{finish}", {"student_id": STUDENT, "answers": answers})
    return STUDENT, row.id, get(
        client, f"/api/student/exam-report/{name}", student_id=STUDENT, exam_id=row.id)


def assert_student_report(report):
    overall = report["overall"]
    assert_counts(overall)
    assert (overall["score_percent"], overall["accuracy_percent"]) == (SCORE, ACCURACY)
    area, = report["improvement_areas"]
    assert (area["score_percent"], area["accuracy_percent"]) == (SCORE, ACCURACY)


def assert_exam_staff_reports(main, db, client, student, name):
    program = student.split("_")[1]
    today = main.center_today(db, "SYD").isoformat()

    report = get(client, "/api/reports/student", student_id=student, exam=name, date=today,
                 class_name=program)
    assert_counts(report["summary"])
    assert (report["summary"]["score"], report["summary"]["accuracy"]) == (SCORE, ACCURACY)
    assert report["summary"]["result"] == "Fail"
    topic, = report["topics"]
    assert_counts(topic)
    assert report["improvement_areas"][0]["weakness"] == 100 - SCORE

    group = get(client, "/api/reports/class", class_name=program, class_year="Year 5",
                center_code="SYD", exam=name, date=today)
    row, = group["reports"][0]["leaderboard"]
    assert (row["score"], row["accuracy"]) == (SCORE, round(ACCURACY))

    assert_progress(get(client, "/api/reports/student/cumulative-overall",
                        student_id=student, exam=name.removeprefix("oc_"),
                        attempt_dates=[today]))


def assert_progress(report):
    attempt, = report["attempts"]
    assert (attempt["score"], attempt["accuracy"]) == (SCORE, ACCURACY)
    assert (attempt["correct_answers"], attempt["questions_attempted"],
            attempt["total_questions"]) == (2, 3, 5)


def assert_homework_staff_reports(main, db, client, student, number, subject, topic="Logic"):
    program = student.split("_")[1]
    today = main.center_today(db, "SYD").isoformat()
    group = get(client, "/api/reports/homework/class", center_code="SYD", class_name=program,
                class_year="Year 5", homework_exam_id=number, date=today, subject=subject)
    row, = group["students"]
    assert_counts(row)
    assert (row["score"], row["accuracy"]) == (SCORE, ACCURACY)
    assert (group["average_score"], group["highest_score"]) == (SCORE, SCORE)

    who = dict(student_id=student, center_code="SYD", subject=subject)
    attempt = row["homework_attempt_id"]
    report = get(client, "/api/reports/homework/student", homework_exam_id=number,
                 homework_attempt_id=attempt, **who)
    assert_counts(report["summary"])
    assert (report["summary"]["score"], report["summary"]["accuracy"]) == (SCORE, ACCURACY)
    assert report["summary"]["result"] == "Fail"
    assert report["improvement_areas"][0]["weakness"] == 100 - SCORE

    assert_progress(get(client, "/api/reports/homework/cumulative", topic=topic,
                        homework_attempt_ids=[attempt], **who))


def assert_saved_homework(main, db, prefix):
    """The saved row the staff homework reports and readiness start from."""
    rows = [row for mapper in main.Base.registry.mappers
            if mapper.class_.__name__.startswith(prefix)
            and hasattr(mapper.class_, "score_percent")
            for row in db.query(mapper.class_)]
    saved, = rows
    assert (saved.score_percent, saved.accuracy) == (SCORE, ACCURACY)


@pytest.mark.parametrize("exam", CHOICE_REPORTS)
def test_thinking_and_maths(main, db, client, monkeypatch, exam):
    student, number, report = hand_in_choices(main, db, client, monkeypatch, exam)
    assert_student_report(report)
    name = CHOICE_REPORTS[exam][1]
    if exam.endswith("homework"):
        assert_saved_homework(main, db, "AdminHomeworkExamReport")
        assert_homework_staff_reports(main, db, client, student, number, name)
    else:
        assert_exam_staff_reports(main, db, client, student, name)


@pytest.mark.parametrize("exam", READING_EXAMS)
def test_reading(main, db, client, exam):
    student, number, report = hand_in_reading(main, db, client, exam)
    assert_counts(report["overall"])
    for row in (report["overall"], report["topics"][0]):
        assert (row["score"], row["accuracy"]) == (SCORE, ACCURACY)
    if exam.endswith("homework"):
        assert_saved_homework(main, db, "AdminHomeworkExamReport")
        assert_homework_staff_reports(
            main, db, client, student, number, "reading_comprehension", topic="main_idea")
        return
    assert_exam_staff_reports(main, db, client, student, READING_NAMES[exam])
    build = {"selective": main.build_reading_topic_report,
             "oc": main.build_oc_reading_topic_report}[exam]
    printed = build(student_id=student, exam_id=number, db=db)
    assert (printed["overall"]["score_percent"],
            printed["overall"]["accuracy_percent"]) == (SCORE, ACCURACY)
    topic, = printed["topic_breakdown"]
    assert (topic["accuracy_percent"], topic["not_attempted"]) == (ACCURACY, 2)


@pytest.mark.parametrize("exam", EXAMS)
def test_naplan(main, db, client, exam):
    student, number, report = hand_in_naplan(main, db, client, exam)
    assert_student_report(report)
    if exam.endswith("homework"):
        assert_saved_homework(main, db, "AdminHomeworkExamReport")
        assert_homework_staff_reports(main, db, client, student, number, NAPLAN_NAMES[exam])
    else:
        assert_exam_staff_reports(main, db, client, student, NAPLAN_NAMES[exam])


def test_selective_thinking_counts_its_marks_towards_readiness(main, db, client, monkeypatch):
    hand_in_choices(main, db, client, monkeypatch, "selective thinking")
    report = db.query(main.AdminExamReport).one()
    assert (report.exam_type, report.overall_score) == ("thinking_skills", SCORE)
    assert report.readiness_band == "Not Yet Selective Ready"
