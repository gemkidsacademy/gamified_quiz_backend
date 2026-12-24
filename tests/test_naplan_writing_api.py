"""NAPLAN essays marked out of 47 or 48 in every report, next to earlier ones out of 25.

Needs TEST_DATABASE_URL, like test_center_dates_api.py, which it shares its
fixtures with.
"""
from datetime import datetime, timedelta, timezone

import pytest

from test_center_dates_api import client, db, main  # noqa: F401
from test_exam_results_api import ESSAY, ai, readiness, says, start, submit  # noqa: F401
from test_exam_scores_api import get
from test_naplan_writing import naplan_reply

WHO = {"student_id": "SYD_naplan"}
EARLIER = {"overall_score": 20, "selective_readiness_band": "On track", "teacher_feedback": "",
           "categories": {"ideas_content": {"score": 4, "strengths": [], "improvements": []}}}
NEW, PERCENT, LEVEL = 24, 51.06, "Strong"  # 24 of 47 in Year 5
HOMEWORK_URL = "/api/student/submit-homework-writing"


def assert_result(result):
    assert (result["score"], result["max_score"]) == (NEW, 47)
    assert result["selective_readiness_band"] == LEVEL
    assert len(result["evaluation"]["categories"]) == 10


def assert_progress(report):
    """From 20 of 25 (80%) to 24 of 47 (51%) is a decline, although 24 is more than 20."""
    attempts = report["attempts"]
    assert [(a["score"], a["max_score"], round(a["accuracy"])) for a in attempts] == [
        (20, 25, 80), (24, 47, 51)]
    if "summary" in report:
        assert report["summary"]["trend"] == "declining"


@pytest.fixture
def student(main, db):
    return db.query(main.Student).filter_by(student_id="SYD_naplan").one()


def test_exam_essay_in_every_report(main, db, client, ai, student):
    sat = datetime.now(timezone.utc) - timedelta(days=3)
    exam = main.GeneratedExamWriting(
        class_name="naplan", class_year="Year 5", center_code="SYD", subject="writing",
        topic="Narrative", difficulty="easy", question_text="Q", duration_minutes=30,
        is_current=False)
    db.add(exam)
    db.flush()
    old = main.StudentExamWriting(
        student_id=student.id, exam_id=exam.id, started_at=sat, completed_at=sat,
        answer_text=ESSAY, ai_evaluation_json=EARLIER, ai_score=20)
    db.add(old)
    db.flush()
    db.add_all([
        main.AdminExamReport(
            student_id=student.student_id, exam_attempt_id=old.id, exam_type="writing",
            overall_score=20, readiness_band="Ready", school_guidance_level="x", created_at=sat),
        main.AdminExamResponseWriting(
            student_id=student.student_id, exam_attempt_id=old.id, exam_id=exam.id,
            topic="Narrative", essay_text=ESSAY, writing_score=20, readiness_band="x",
            ai_evaluation_json=EARLIER, created_at=sat),
        main.StudentWritingSnapshot(
            student_id=student.student_id, exam_attempt_id=old.id, exam_id=exam.id,
            topic="Narrative", question_text="Q", essay_text=ESSAY, word_count=12,
            writing_score=20, readiness_band="x", ai_evaluation_json=EARLIER, created_at=sat),
    ])
    db.commit()

    start(main, db, client, "naplan")
    ai.side_effect = [says(naplan_reply(only=NEW))]
    assert submit(client, "naplan")["writing_score"] == NEW
    # The other exams' five categories are not in what the AI is asked.
    assert "persuasive_devices" not in ai.call_args.kwargs["input"]
    assert "audience_purpose_form" not in ai.call_args.kwargs["input"]

    result = get(client, "/api/exams/writing/result", **WHO)
    assert_result(result)
    number = result["attempt_id"]
    assert_result(get(client, "/api/exams/writing/result-by-attempt", attempt_id=number))
    before = get(client, "/api/exams/writing/result-by-attempt", attempt_id=old.id)
    assert (before["score"], before["max_score"]) == (20, 25)
    history = get(client, "/api/exams/writing/history-by-attempt", attempt_id=number)
    assert {(h["score"], h["max_score"]) for h in history} == {(24, 47), (20, 25)}

    today = main.local_date(db.query(main.AdminExamReport).filter_by(
        exam_attempt_id=number).one().created_at, "Australia/Sydney").isoformat()
    summary = get(client, "/api/reports/student/writing", date=today, **WHO)["summary"]
    assert (summary["total_questions"], summary["correct"], summary["incorrect"]) == (47, 24, 23)
    assert (summary["score"], summary["result"]) == (51, LEVEL)

    url = "/api/reports/student/writing/cumulative"
    assert_progress(get(client, url, **WHO))
    assert_progress(get(client, url, topic="Narrative", **WHO))
    assert_progress(get(client, "/api/reports/student/cumulative-overall", exam="writing",
                        attempt_dates=[main.local_date(sat, "Australia/Sydney").isoformat(), today], **WHO))
    listed, = get(client, "/api/admin/students/SYD_naplan/selective-reports", exam_date=today)
    assert (listed["overall_score"], listed["max_score"]) == (24, 47)

    raw = db.query(main.AdminExamRawScore).one()
    assert (raw.total_questions, raw.correct_answers, raw.wrong_answers) == (47, 24, 23)
    assert raw.accuracy_percent == PERCENT


def test_blank_exam_essay_is_zero_out_of_the_official_total(main, db, client, ai):
    start(main, db, client, "naplan")
    assert submit(client, "naplan", text="")["writing_score"] == 0
    ai.assert_not_called()
    result = get(client, "/api/exams/writing/result", **WHO)
    assert (result["score"], result["max_score"]) == (0, 47)


def test_homework_essay_in_every_report(main, db, client, ai, student):
    db.add(main.GeneratedHomeworkWriting(
        class_name="naplan", class_year="Year 5", center_code="SYD", subject="writing",
        topic="Narrative", difficulty="easy", question_text="Q", duration_minutes=30,
        is_current=True))
    db.commit()
    response = client.post("/api/student/start-homework-writing", params=WHO)
    assert response.status_code == 200, response.text
    ai.side_effect = [says(naplan_reply(only=NEW))]
    assert submit(client, "naplan", url=HOMEWORK_URL)["writing_score"] == NEW

    result = get(client, "/api/student/homework-writing-report", **WHO)
    assert_result(result)
    number = result["attempt_id"]
    assert_result(get(client, "/api/student/homework-writing-result-by-attempt", attempt_id=number))
    history = get(client, "/api/student/homework-writing-history-by-attempt", attempt_id=number)
    assert [(h["score"], h["max_score"]) for h in history] == [(24, 47)]

    saved = db.query(main.AdminHomeworkExamReportsWriting).one()
    assert (saved.writing_score, saved.score_percent, saved.readiness_band) == (NEW, PERCENT, LEVEL)
    homework, date = saved.homework_exam_id, main.local_date(
        saved.completed_at, "Australia/Sydney").isoformat()

    report = get(client, "/api/reports/homework/student", homework_exam_id=homework,
                 homework_attempt_id=number, center_code="SYD", **WHO)
    assert (report["summary"]["score"], report["summary"]["accuracy"]) == (NEW, PERCENT)
    assert report["evaluation"]["max_score"] == 47
    assert report["improvement_areas"][0]["topic"] == "Audience"

    group = get(client, "/api/reports/homework/class", center_code="SYD", class_name="naplan",
                class_year="Year 5", homework_exam_id=homework, date=date, subject="writing")
    row, = group["students"]
    assert (row["writing_score"], row["max_score"], row["score"]) == (NEW, 47, PERCENT)
    assert group["average_score"] == PERCENT

    # An earlier homework essay, out of 25.
    old = main.AdminHomeworkExamResponseWriting(
        student_id=student.student_id, center_code="SYD", homework_exam_id=homework,
        homework_attempt_id=number + 100, topic="Narrative", essay_text=ESSAY,
        writing_score=20, ai_evaluation_json=EARLIER,
        attempt_completed_at=saved.completed_at - timedelta(days=3))
    db.add(old)
    db.commit()
    assert_progress(get(
        client, "/api/reports/homework/cumulative", topic="Narrative", center_code="SYD",
        subject="naplan_writing", homework_attempt_ids=[number, number + 100], **WHO))


def test_selective_readiness_counts_a_naplan_essay_by_its_percentage(main, db, client):
    student = db.query(main.Student).filter_by(student_id="SYD_selective").one()
    db.add(main.GeneratedExamWriting(
        id=1, class_name="naplan", class_year="Year 5", center_code="SYD", subject="writing",
        topic="Persuasive", difficulty="easy", question_text="Q", is_current=False))
    db.flush()
    db.add(main.StudentExamWriting(
        id=1, student_id=student.id, exam_id=1, ai_evaluation_json={"max_score": 48}))
    db.commit()
    report = readiness(main, db, client, writing=24)
    assert report["components"]["writing"]["percent"] == 12.5
    assert report["overall_percent"] == 72.5  # 80, 80, 80 and 50
