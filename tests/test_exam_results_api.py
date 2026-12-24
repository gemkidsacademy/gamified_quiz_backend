"""Writing submission and selective readiness, through the real app.

Needs TEST_DATABASE_URL, like test_center_dates_api.py, which it shares its
fixtures with.
"""
from datetime import datetime, timezone
from unittest import mock

import pytest

from test_center_dates_api import client, db, main  # noqa: F401
from test_naplan_writing import naplan_reply
from test_selective_writing import selective_reply
from test_writing_marking import reply

ESSAY = "It rained all day and we went out to play in it."

PROGRAMS = {
    "selective": ("Year 5", "/api/student/start-writing-exam"),
    "oc": ("Year 5", "/api/student/start-oc-writing-exam"),
    "naplan": ("5", "/api/student/start-naplan-writing-exam"),
}
each_program = pytest.mark.parametrize("program", PROGRAMS)


@pytest.fixture
def ai(main):
    """The AI marker; set ai.side_effect to its replies."""
    with mock.patch.object(main, "client") as fake:
        create = fake.responses.create
        yield create


def says(text):
    return mock.Mock(output_text=text)


def marks(program, score):
    """The AI's reply that gives this score."""
    if program == "naplan":
        return naplan_reply(only=score)
    return selective_reply(score) if program == "selective" else reply(score)


def start(main, db, client, program):
    class_year, url = PROGRAMS[program]
    db.add(main.GeneratedExamWriting(
        class_name=program, class_year=class_year, center_code="SYD",
        subject="writing", topic="Narrative", difficulty="easy",
        question_text="Write about rain.", duration_minutes=30, is_current=True))
    db.commit()
    response = client.post(url, params={"student_id": f"SYD_{program}"})
    assert response.status_code == 200, response.text


def submit(client, program, text=ESSAY, url="/api/exams/writing/submit"):
    response = client.post(
        url, params={"student_id": f"SYD_{program}"},
        json={"answer_text": text, "writing_type": "Narrative"})
    assert response.status_code == 200, response.text
    return response.json()


@each_program
def test_badly_formatted_marks_do_not_stop_a_submission(main, db, client, ai, program):
    start(main, db, client, program)
    ai.side_effect = [says("```json\n" + marks(program, 20) + "\n```")]
    assert submit(client, program)["writing_score"] == 20

    attempt = db.query(main.StudentExamWriting).one()
    assert attempt.answer_text == ESSAY
    assert attempt.ai_score == 20


@each_program
def test_essay_is_kept_and_can_be_marked_later(main, db, client, ai, program):
    start(main, db, client, program)
    ai.side_effect = TimeoutError
    result = submit(client, program)
    assert result["marking_pending"] is True
    assert result["writing_score"] is None

    attempt = db.query(main.StudentExamWriting).one()
    assert attempt.answer_text == ESSAY
    assert attempt.completed_at is not None
    report = main.AdminExamOCReport if program == "oc" else main.AdminExamReport
    assert db.query(report).count() == 0

    result_url = f"/api/exams/{'oc-' if program == 'oc' else ''}writing/result"
    who = {"student_id": f"SYD_{program}"}
    waiting = client.get(result_url, params=who)
    assert waiting.status_code == 404
    assert waiting.json()["detail"] == main.WRITING_NOT_MARKED

    # Marking again uses the saved essay, not whatever is sent now.
    sat = datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc)
    attempt.completed_at = sat
    db.commit()
    ai.side_effect = [says(marks(program, 18))]
    assert submit(client, program, text="A different essay")["writing_score"] == 18
    assert ESSAY in ai.call_args.kwargs["input"]
    db.expire_all()
    assert db.query(main.StudentWritingSnapshot).one().essay_text == ESSAY
    assert db.query(report).one().created_at == sat

    assert client.get(result_url, params=who).json()["score"] == 18

    # Once marked, it cannot be submitted again.
    again = client.post(
        "/api/exams/writing/submit", params={"student_id": f"SYD_{program}"},
        json={"answer_text": "More", "writing_type": "Narrative"})
    assert again.status_code == 404


def test_blank_essay_scores_zero_without_the_ai(main, db, client, ai):
    start(main, db, client, "selective")
    assert submit(client, "selective", text="")["writing_score"] == 0
    ai.assert_not_called()


def test_homework_essay_is_not_given_zero_when_marking_fails(main, db, client, ai):
    db.add(main.GeneratedHomeworkWriting(
        class_name="selective", class_year="Year 5", center_code="SYD",
        subject="writing", topic="Narrative", difficulty="easy",
        question_text="Write about rain.", duration_minutes=30, is_current=True))
    db.commit()
    started = client.post("/api/student/start-homework-writing",
                          params={"student_id": "SYD_selective"})
    assert started.status_code == 200, started.text
    url = "/api/student/submit-homework-writing"

    ai.side_effect = TimeoutError
    assert submit(client, "selective", url=url)["marking_pending"] is True
    assert db.query(main.StudentHomeworkWriting).one().answer_text == ESSAY
    assert db.query(main.AdminHomeworkExamReportsWriting).count() == 0

    waiting = client.get("/api/student/homework-writing-report",
                         params={"student_id": "SYD_selective"})
    assert waiting.json()["detail"] == main.WRITING_NOT_MARKED

    ai.side_effect = [says(selective_reply(20))]
    assert submit(client, "selective", url=url)["writing_score"] == 20
    db.expire_all()
    report = db.query(main.AdminHomeworkExamReportsWriting).one()
    assert (report.writing_score, report.score_percent) == (20, 80)
    assert db.query(main.AdminHomeworkExamResponseWriting).one().essay_text == ESSAY
    marks = db.query(main.StudentHomeworkWriting).one().report_json["categories"]
    assert [(part["score"], part["max_score"]) for part in marks.values()] == [(15, 15), (5, 10)]


def test_selective_essay_in_the_printed_report(main, db, client, ai):
    start(main, db, client, "selective")
    ai.side_effect = [says(selective_reply(18))]
    submit(client, "selective")
    attempt = db.query(main.StudentExamWriting).one()
    report = main.build_writing_topic_report_by_attempt(attempt_id=attempt.id, db=db)
    assert [(row["topic"], row["correct"], row["total_questions"])
            for row in report["topic_breakdown"]] == [
        ("Content, Form, Organisation and Style", 15, 15),
        ("Sentences, Punctuation and Spelling", 3, 10)]
    assert report["overall"]["score_percent"] == 72
    # One part is the strength and the other the area to improve, never both.
    assert [row["correct"] for row in report["top_strengths"]] == [15]
    assert [row["correct"] for row in report["improvement_areas"]] == [3]


# ------------------------------------------------------ selective readiness


def readiness(main, db, client, writing, others=80, earlier=()):
    """One student's report, after the given students' profiles were saved."""
    sat = datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc)
    student = db.query(main.Student).filter_by(student_id="SYD_selective").one()
    for number, percent in enumerate(earlier):
        db.add(main.SelectiveProfileReport(
            student_id=f"other{number}", exam_date=sat.date(),
            student_year=student.student_year, gender="Unknown",
            reading_percent=percent, maths_percent=percent,
            thinking_percent=percent, writing_percent=percent,
            profile_score=percent, readiness_band="x"))
    exam = main.Exam(class_name="selective", subject="mathematical_reasoning",
                     class_year=5, center_code="SYD", questions=[])
    reading = main.GeneratedExamReading(
        class_name="selective", class_year="5", center_code="SYD", subject="reading",
        difficulty="mixed", total_questions=0, exam_json={})
    db.add_all([exam, reading])
    db.flush()
    db.add_all([
        main.StudentExamMathematicalReasoning(student_id=student.id, exam_id=exam.id),
        main.StudentExamReading(student_id=student.id, exam_id=reading.id),
    ])
    marks = {"reading": others, "mathematical_reasoning": others,
             "thinking_skills": others, "writing": writing}
    for subject, mark in marks.items():
        db.add(main.AdminExamReport(
            student_id=student.student_id, exam_attempt_id=1, exam_type=subject,
            overall_score=mark, readiness_band="x", school_guidance_level="x",
            created_at=sat))
    db.commit()
    return view_readiness(main, client)


def view_readiness(main, client):
    names = ("build_thinking_skills_topic_report", "build_mathematical_reasoning_topic_report",
             "build_reading_topic_report", "build_writing_topic_report_by_attempt")
    patches = [mock.patch.object(main, name, return_value={}) for name in names]
    for patch in patches:
        patch.start()
    try:
        response = client.post(
            "/api/admin/students/SYD_selective/overall-selective-report",
            params={"exam_date": "2026-12-10"})
    finally:
        mock.patch.stopall()
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("writing, percent, band", [
    (20, 80, "Fully Selective Ready"),
    (25, 85, "Fully Selective Ready"),
    (10, 70, "Strong Selective Potential"),
    (0, 60, "Borderline Selective"),
])
def test_writing_counts_as_a_mark_out_of_25(main, db, client, writing, percent, band):
    report = readiness(main, db, client, writing)
    assert report["overall_percent"] == percent
    assert report["readiness_band"] == band
    # The report page shows the writing mark itself.
    assert report["components"]["writing"]["percent"] == writing


def test_comparison_finds_students_in_the_same_year(main, db, client):
    report = readiness(main, db, client, writing=20, earlier=[50] * 9)
    for subject in ("reading", "maths", "thinking", "writing"):
        assert report["benchmark_bands"][subject] == {"overall": "top_10", "gender": "top_10"}


def test_profile_score_counts_the_four_tests_equally(main, db, client):
    report = readiness(main, db, client, writing=10)  # 80, 80, 80 and 40
    assert report["profile_score"] == 70

    # A report made with the earlier weights keeps its score when it is opened.
    db.query(main.SelectiveProfileReport).one().profile_score = 74
    db.commit()
    assert view_readiness(main, client)["profile_score"] == 74


def test_homework_profile_score_counts_the_four_tests_equally(main, db):
    student = db.query(main.Student).filter_by(student_id="SYD_selective").one()
    components = {"reading": 80, "mathematical_reasoning": 80, "thinking_skills": 80,
                  "writing": {"score_percent": 40}}
    metrics = main.sync_selective_homework_profile_report_record(
        db, student, datetime(2026, 12, 10).date(), components, 70, "x")
    assert metrics["profile_score"] == 70
