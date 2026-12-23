"""Dates in the API follow each centre's own timezone.

These tests run the real app against PostgreSQL. They are skipped unless
TEST_DATABASE_URL names an empty database that they may fill and wipe:

    TEST_DATABASE_URL=postgresql://postgres@localhost/test pytest tests/test_center_dates_api.py
"""
import json
import os
import sys
from datetime import date, datetime, time, timezone
from unittest import mock

import pytest

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
if not TEST_DATABASE_URL:
    pytest.skip("TEST_DATABASE_URL is not set", allow_module_level=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 10:30 on Saturday 19 Dec in Sydney, still 17:30 on Friday 18 Dec in Dallas.
SATURDAY_MORNING = datetime(2026, 12, 18, 23, 30, tzinfo=timezone.utc)

CENTRES = {
    "SYD": ("Australia/Sydney", "2026-12-19", "Saturday"),
    "MEL": ("Australia/Melbourne", "2026-12-19", "Saturday"),
    "DAL": ("America/Chicago", "2026-12-18", "Friday"),
}
each_centre = pytest.mark.parametrize("centre", CENTRES)


def fake_service_account():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return json.dumps({
        "type": "service_account",
        "project_id": "test",
        "private_key_id": "test",
        "private_key": key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
        "client_email": "test@test.iam.gserviceaccount.com",
        "client_id": "1",
        "token_uri": "https://oauth2.googleapis.com/token",
    })


@pytest.fixture(scope="session")
def main():
    account = fake_service_account()
    os.environ.update({
        "DATABASE_URL": TEST_DATABASE_URL,
        "AUTH_MODE": "off",
        "OPENAI_API_KEY": "test",
        "TWILIO_ACCOUNT_SID": "ACtest",
        "TWILIO_AUTH_TOKEN": "test",
        "GOOGLE_APPLICATION_CREDENTIALS_JSON": account,
        "NOTIFICATION_GOOGLE_APPLICATION_CREDENTIALS_JSON": account,
        "NOTIFICATION_BUCKET_NAME": "test",
        "GCP_SERVICE_ACCOUNT_JSON": account,
    })
    # The scheduler must not run jobs during the tests.
    with mock.patch("apscheduler.schedulers.background.BackgroundScheduler.start"):
        import main as app_module
    app_module.Base.metadata.create_all(bind=app_module.engine)
    return app_module


@pytest.fixture
def db(main):
    session = main.SessionLocal()
    tables = ", ".join(f'"{t.name}"' for t in main.Base.metadata.sorted_tables)
    session.execute(main.text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    for number, (code, (zone, _, _)) in enumerate(CENTRES.items(), start=1):
        session.add(main.Center(center_code=code, center_name=code, time_zone=zone))
        for class_name in ("selective", "oc", "naplan"):
            session.add(main.Student(
                id=str(number * 10 + ("selective", "oc", "naplan").index(class_name)),
                student_id=f"{code}_{class_name}",
                password="x",
                name=f"{code} {class_name}",
                parent_email=f"{code}.{class_name}@example.com",
                class_name=class_name,
                class_day="Saturday",
                student_year="Year 5",
                center_code=code,
                center_name=code,
            ))
    session.commit()
    yield session
    session.close()


@pytest.fixture
def client(main):
    from fastapi.testclient import TestClient

    return TestClient(main.app)


def get(client, url, **params):
    response = client.get(url, params=params)
    assert response.status_code == 200, f"{url}: {response.status_code} {response.text}"
    return response.json()


def at(moment):
    """Freezes the clock that academy_time reads."""
    import academy_time

    patched = mock.patch.object(academy_time, "datetime", wraps=datetime)
    fake = patched.start()
    fake.now = lambda tz=None: moment.astimezone(tz)
    return patched


@pytest.fixture
def saturday_morning():
    patched = at(SATURDAY_MORNING)
    yield
    patched.stop()


# ---------------------------------------------------------------- helpers


def test_centre_code_is_matched_like_the_other_endpoints_do(main, db):
    assert main.get_center_time_zone(db, " dal ") == "America/Chicago"
    assert main.get_center_time_zone(db, None) == "Australia/Sydney"
    assert main.get_student_time_zone(db, "dal_OC ") == "America/Chicago"
    assert main.get_student_time_zone(db, None) == "Australia/Sydney"


def test_sql_and_python_dates_agree_with_or_without_a_column_timezone(main, db):
    naive = SATURDAY_MORNING.replace(tzinfo=None)
    db.add(main.StudentWritingSnapshot(
        student_id="x", exam_attempt_id=1, essay_text="x", created_at=naive,
    ))
    db.commit()
    for zone, expected, _ in CENTRES.values():
        in_sql = db.query(
            main.sql_local_date(main.StudentWritingSnapshot.created_at, zone)
        ).scalar()
        assert str(in_sql) == expected
        assert str(main.local_date(naive, zone)) == expected
        assert str(main.local_date(SATURDAY_MORNING, zone)) == expected


# ---------------------------------------------------------------- reports


def add_selective_reports(main, db, centre):
    for number, exam_type in enumerate(
        ("reading", "mathematical_reasoning", "thinking_skills", "writing"), start=1
    ):
        db.add(main.AdminExamReport(
            student_id=f"{centre}_selective", exam_attempt_id=number,
            exam_type=exam_type, overall_score=80, readiness_band="x",
            school_guidance_level="x", created_at=SATURDAY_MORNING,
        ))
    db.commit()


@each_centre
def test_selective_report_dates_lead_to_the_report(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    student = f"{centre}_selective"
    add_selective_reports(main, db, centre)

    base = f"/api/admin/students/{student}"
    assert get(client, f"{base}/selective-report-dates") == [expected]
    assert get(client, "/api/exams/dates", exam="reading", student_id=student) == {"dates": [expected]}

    reports = get(client, f"{base}/selective-reports", exam_date=expected)
    assert {report["exam_date"] for report in reports} == {expected}
    response = client.post(f"{base}/overall-selective-report", params={"exam_date": expected})
    # It goes on to need the exam attempts, which this test does not set up.
    assert "No exams found" not in response.text
    assert "Incomplete exams" not in response.text


@each_centre
def test_writing_dates_lead_to_the_report(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    student = f"{centre}_selective"
    add_selective_reports(main, db, centre)
    assert expected in str(get(client, "/api/exams/writing/dates", student_id=student))
    assert get(client, "/api/exams/writing/history", student_id=student)[0]["date"] == (
        date.fromisoformat(expected).strftime("%d %b %Y")
    )


@each_centre
def test_oc_report_dates_lead_to_the_report(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    student = f"{centre}_oc"
    for number, exam_type in enumerate(
        ("reading", "mathematical_reasoning", "thinking_skills"), start=1
    ):
        db.add(main.AdminExamOCReport(
            student_id=student, exam_attempt_id=number, exam_type=exam_type,
            overall_score=80, created_at=SATURDAY_MORNING,
        ))
    db.commit()
    base = f"/api/admin/students/{student}"
    assert get(client, f"{base}/oc-report-dates") == [expected]
    response = client.post(f"{base}/overall-oc-report", params={"exam_date": expected})
    assert "No OC reports found" not in response.text
    assert "Missing OC subjects" not in response.text


@each_centre
def test_oc_exam_date_with_a_time_starts_with_the_centre_date(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    internal_id = db.query(main.Student.id).filter_by(student_id=f"{centre}_oc").scalar()
    db.add(main.AdminExamResponseOCThinkingSkills(
        student_id=int(internal_id), exam_id=1, exam_attempt_id=1, q_id=1,
        topic="x", is_correct=True, submitted_at=SATURDAY_MORNING,
    ))
    db.commit()
    dates = get(
        client, "/api/exams/dates/oc", exam="oc_thinking_skills", student_id=f"{centre}_oc"
    )["dates"]
    assert [value.split("T")[0] for value in dates] == [expected]
    assert datetime.fromisoformat(dates[0]) == SATURDAY_MORNING


@each_centre
def test_naplan_exam_and_class_dates(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    student = db.query(main.Student).filter_by(student_id=f"{centre}_naplan").one()
    exam = main.ExamNaplanNumeracy(
        year=5, center_code=centre, class_name="naplan", subject="numeracy",
        difficulty="easy", questions=[],
    )
    db.add(exam)
    db.flush()
    attempt = main.StudentExamNaplanNumeracy(
        student_id=student.id, exam_id=exam.id, year=5, duration_minutes=40,
        completed_at=SATURDAY_MORNING,
    )
    db.add(attempt)
    db.flush()
    db.add(main.AdminExamResponseNaplanNumeracy(
        student_id=student.id, exam_id=exam.id, exam_attempt_id=attempt.id, q_id=1,
        topic="Fractions", is_correct=True, created_at=SATURDAY_MORNING,
    ))
    db.commit()

    assert get(
        client, "/api/exams/dates/naplan", exam="naplan_numeracy", student_id=student.student_id
    ) == {"dates": [expected]}
    group = dict(class_name="naplan", center_code=centre, exam="naplan_numeracy")
    assert get(
        client, "/api/classes/naplan/exam-dates", student_year="Year 5", **group
    )["dates"] == [expected]
    get(client, "/api/reports/class", class_year="Year 5", date=expected, **group)


@each_centre
@pytest.mark.parametrize("class_name,exam", [
    ("selective", "reading"), ("selective", "thinking_skills"),
    ("selective", "mathematical_reasoning"), ("selective", "writing"),
    ("oc", "oc_reading"), ("oc", "oc_thinking_skills"),
    ("oc", "oc_mathematical_reasoning"), ("naplan", "naplan_reading"),
    ("naplan", "naplan_numeracy"), ("naplan", "naplan_language_conventions"),
])
def test_class_report_runs_for_every_exam(main, db, client, class_name, exam, centre):
    get(
        client, "/api/reports/class", class_name=class_name, class_year="Year 5",
        center_code=centre, exam=exam, date=CENTRES[centre][1],
    )


@each_centre
def test_class_exam_date_with_a_time_starts_with_the_centre_date(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    internal_id = db.query(main.Student.id).filter_by(student_id=f"{centre}_oc").scalar()
    exam = main.Exam(
        class_name="oc", subject="thinking_skills", class_year=5, questions=[],
        created_at=SATURDAY_MORNING,
    )
    db.add(exam)
    db.flush()
    db.add(main.StudentExamOCThinkingSkills(
        student_id=internal_id, exam_id=exam.id, duration_minutes=40,
        completed_at=SATURDAY_MORNING,
    ))
    db.commit()
    dates = get(
        client, "/api/classes/oc/exam-dates", student_year="Year 5",
        center_code=centre, exam="oc_thinking_skills",
    )["dates"]
    assert [value.split("T")[0] for value in dates] == [expected]


@each_centre
def test_homework_report_dates(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    for class_name, homework_model, extra, model, url in (
        ("selective", main.HomeWorkExam, {}, main.AdminHomeworkExamReport,
         "homework-selective-report-dates"),
        ("oc", main.HomeworkExamOCThinkingSkills, {"difficulty": "easy"},
         main.AdminHomeworkExamReportOCThinkingSkills, "homework-oc-report-dates"),
    ):
        student = db.query(main.Student).filter_by(student_id=f"{centre}_{class_name}").one()
        homework = homework_model(
            class_name=class_name, subject="thinking_skills", class_year=5,
            center_code=centre, questions=[], **extra,
        )
        db.add(homework)
        db.flush()
        db.add(model(
            student_id=student.id if class_name == "selective" else student.student_id,
            homework_exam_id=homework.id, homework_attempt_id=1,
            total_questions=1, correct=1, wrong=0, attempted=1, not_attempted=0,
            center_code=centre, completed_at=SATURDAY_MORNING,
        ))
        db.commit()
        dates = get(client, f"/api/admin/students/{student.student_id}/{url}")
        assert expected in str(dates), (url, dates)


@each_centre
def test_homework_maths_time_is_not_read_as_local_time(main, db, client, centre):
    """This column has no timezone, so the API must say which one it means."""
    student = db.query(main.Student).filter_by(student_id=f"{centre}_selective").one()
    naive = SATURDAY_MORNING.replace(tzinfo=None)
    homework = main.HomeworkExamMathematicalReasoning(class_name="selective", center_code=centre)
    db.add(homework)
    db.flush()
    db.add(main.StudentHomeworkMathematicalReasoning(
        student_id=student.id, homework_id=homework.id, started_at=naive, completed_at=naive,
    ))
    db.commit()
    [row] = get(
        client, "/api/student/homework-dates/mathematical-reasoning",
        student_id=student.student_id,
    )
    assert datetime.fromisoformat(row["date"]) == SATURDAY_MORNING
    assert row["date"].startswith(CENTRES[centre][1])


@each_centre
def test_cumulative_report_dates_lead_to_the_report(main, db, client, centre):
    _, expected, _ = CENTRES[centre]
    student = db.query(main.Student).filter_by(student_id=f"{centre}_naplan").one()
    db.add(main.AdminExamResponseNaplanNumeracy(
        student_id=student.id, exam_id=1, exam_attempt_id=1, q_id=1,
        topic="Fractions", is_correct=True, attempt_completed_at=SATURDAY_MORNING,
    ))
    db.commit()
    report = get(
        client, "/api/reports/student/cumulative", student_id=student.student_id,
        exam="naplan_numeracy", topic="Fractions", attempt_dates=[expected],
    )
    assert expected in json.dumps(report)


# --------------------------------------------- generate an exam from an upload


def question(main, **values):
    return main.Question(
        class_year=5, batch_id=7, difficulty="easy", question_type="mcq",
        question_text="x", question_blocks=[{"type": "text", "content": "x"}],
        options={"A": "1"}, correct_answer="A", topic="x",
        created_at=SATURDAY_MORNING, **values,
    )


def numeracy_question(main, subject):
    return main.QuestionNumeracyLC(
        question_type=1, class_name="naplan", year=5, batch_id=7, subject=subject,
        difficulty="easy", question_blocks=[{"type": "text", "content": "x"}],
        question_text="x", options={"A": "1"}, correct_answer=["A"], topic="x",
        created_at=SATURDAY_MORNING,
    )


def reading_question(main, class_name):
    return main.QuestionReading(
        class_name=class_name, class_year="5", subject="reading comprehension",
        difficulty="easy", topic="x", batch_id=7, total_questions=1,
        exam_bundle={"questions": []}, created_at=SATURDAY_MORNING,
    )


def writing_question(main, class_name):
    return main.WritingQuestionBank(
        class_name=class_name, class_year="5", subject="writing", topic="x",
        difficulty="easy", batch_id=7, question_text="x", question_prompt="x",
        created_at=SATURDAY_MORNING,
    )


def naplan_reading_question(main):
    return main.QuestionNaplanReading(
        passage_id="p", class_name="naplan", subject="reading", year=5, topic="x",
        difficulty="easy", question_type=1, batch_id=7, exam_bundle={"questions": []},
        created_at=SATURDAY_MORNING,
    )


# name: (question, dates URL, batches URL, year sent, generate URLs, payload)
UPLOADS = {
    "selective maths": (
        lambda m: question(m, class_name="selective", subject="mathematical reasoning"),
        ("/api/available-MR-dates", {"class_year": "Year 5"}),
        ("/api/available-mr-batches", {"class_year": "Year 5"}),
        ("/generate-new-mr-latest", "/generate-new-mr-homework-latest"),
        lambda day: {"class_year": 5, "date": day},
    ),
    "selective thinking": (
        lambda m: question(m, class_name="selective", subject="thinking skills"),
        ("/api/available-thinking-dates-new", {"class_year": "Year 5"}),
        ("/api/available-thinking-batches", {"class_year": "Year 5"}),
        ("/api/exams/generate-thinking-skills-latest",
         "/api/exams/generate-thinking-skills-homework-latest"),
        lambda day: {"class_year": 5, "date": day},
    ),
    "oc maths": (
        lambda m: question(m, class_name="oc", subject="mathematical reasoning"),
        ("/api/exams/oc-mathematical-reasoning-dates/Year 5", {}),
        ("/api/available-oc-mr-batches", {"class_year": "Year 5"}),
        ("/api/exams/generate-oc-mathematical-reasoning-latest",
         "/api/exams/generate-oc-mathematical-reasoning-homework-latest"),
        lambda day: {"class_year": "Year 5", "selected_date": day, "date": day},
    ),
    "oc thinking": (
        lambda m: question(m, class_name="oc", subject="thinking skills"),
        ("/api/exams/oc-thinking-skills-dates/5", {}),
        ("/api/available-oc-thinking-batches", {"class_year": "Year 5"}),
        ("/api/exams/generate-oc-thinking-skills-latest",
         "/api/exams/generate-oc-thinking-skills-homework-latest"),
        lambda day: {"class_year": "Year 5", "selected_date": day, "date": day},
    ),
    "selective reading": (
        lambda m: reading_question(m, "selective"),
        ("/api/available-reading-dates", {"class_year": "Year 5"}),
        ("/api/available-reading-batches", {"class_year": "Year 5"}),
        ("/api/exams/generate-reading-latest", "/api/exams/generate-reading-homework-latest"),
        lambda day: {"class_name": "selective", "class_year": "5", "selected_date": day},
    ),
    "oc reading": (
        lambda m: reading_question(m, "oc"),
        ("/api/exams/oc-reading-dates/Year 5", {}),
        ("/api/available-oc-reading-batches", {"class_year": "Year 5"}),
        ("/api/exams/generate-oc-reading-latest", "/api/exams/generate-oc-reading-homework-latest"),
        lambda day: {"class_name": "oc", "class_year": "5", "selected_date": day},
    ),
    "selective writing": (
        lambda m: writing_question(m, "selective"),
        ("/api/writing/upload-dates/Year 5", {}),
        ("/api/writing/available-batches", {"class_year": "Year 5", "class_name": "selective"}),
        ("/api/exams/generate-writing-latest", "/api/exams/generate-writing-homework-latest"),
        lambda day: {"class_year": "Year 5", "selected_date": day},
    ),
    "oc writing": (
        lambda m: writing_question(m, "OC"),
        ("/api/writing/upload-dates/Year 5", {}),
        ("/api/writing/available-batches", {"class_year": "Year 5", "class_name": "OC"}),
        ("/api/exams/generate-oc-writing-latest", "/api/exams/generate-oc-writing-homework-latest"),
        lambda day: {"class_year": "Year 5", "selected_date": day},
    ),
    "naplan writing": (
        lambda m: writing_question(m, "Naplan"),
        ("/api/writing/upload-dates/Year 5", {}),
        ("/api/writing/available-batches", {"class_year": "Year 5", "class_name": "Naplan"}),
        ("/api/exams/generate-naplan-writing-latest",
         "/api/exams/generate-naplan-writing-homework-latest"),
        lambda day: {"class_year": "Year 5", "selected_date": day},
    ),
    "naplan numeracy": (
        lambda m: numeracy_question(m, "numeracy"),
        ("/naplan/numeracy/dates/5", {}),
        ("/naplan/numeracy/available-batches", {"class_year": "5"}),
        ("/naplan/numeracy/generate-exam-latest", "/naplan/numeracy/generate-homework-latest"),
        lambda day: {"class_year": 5, "selected_date": day},
    ),
    "naplan language": (
        lambda m: numeracy_question(m, "language conventions"),
        ("/naplan/language-conventions/dates/5", {}),
        ("/naplan/language-conventions/available-batches", {"year": "5"}),
        ("/naplan/language-conventions/generate-exam-latest",
         "/naplan/language-conventions/generate-homework-latest"),
        lambda day: {"year": 5, "selected_date": day},
    ),
    "naplan reading": (
        naplan_reading_question,
        ("/naplan/reading/upload-dates/5", {}),
        ("/naplan/reading/available-batches", {"year": "5"}),
        ("/naplan/reading/generate-exam-latest", "/naplan/reading/generate-homework-latest"),
        lambda day: {"year": 5, "selected_date": day},
    ),
}


@each_centre
@pytest.mark.parametrize("kind", ["exam", "homework"])
@pytest.mark.parametrize("upload", UPLOADS)
def test_an_upload_can_be_found_and_used_by_its_date(main, db, client, upload, kind, centre):
    make, dates_call, batches_call, generate_urls, payload = UPLOADS[upload]
    _, expected, _ = CENTRES[centre]
    db.add(make(main))
    db.commit()

    url, params = dates_call
    dates = get(client, url, center_code=centre, **params)
    dates = dates["dates"] if isinstance(dates, dict) else dates
    assert [str(value) for value in dates] == [expected]

    url, params = batches_call
    batches = get(client, url, center_code=centre, date=expected, **params)
    assert "7" in json.dumps(batches)

    # Generating needs a whole exam's worth of data, so only check that the
    # date found the question: the endpoints answer "no questions" if not.
    url = generate_urls[["exam", "homework"].index(kind)]
    response = client.post(url, json={
        "batch_id": 7, "center_code": centre, **payload(expected),
    })
    text = response.text.lower()
    assert response.status_code != 422, text
    assert not ("no " in text and "question" in text), f"{url}: {text}"


# ------------------------------------------------------- today at the centre


@each_centre
def test_weekly_quiz_run_uses_the_day_at_the_centre(main, db, centre, saturday_morning):
    _, expected, weekday = CENTRES[centre]
    main.generate_weekly_quizzes(center_code=centre, db=db)
    run = db.query(main.SchedulerRun).filter_by(center_code=centre).one()
    assert (str(run.run_date), run.weekday) == (expected, weekday)
    assert str(run.started_at.date()) == expected
    assert str(run.completed_at.date()) == expected


@each_centre
def test_student_gets_a_quiz_on_the_first_day_of_term(main, db, client, centre, saturday_morning):
    """On Saturday 19 Dec, day 1 of the term, the Dallas centre is still on Friday."""
    db.add(main.AcademicTerm(
        center_code=centre, term_name="T", start_date=date(2026, 12, 19),
        end_date=date(2027, 1, 29), number_of_weeks=6, is_active=True,
    ))
    db.commit()
    response = client.post(
        "/student/current-gamified-quiz", json={"student_id": f"{centre}_selective"}
    )
    outside_term = "outside the active academic term" in response.text
    assert outside_term == (centre == "DAL"), response.text


@each_centre
def test_scheduler_settings_take_the_timezone_of_the_centre(main, db, client, centre):
    settings = dict.fromkeys(
        ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"), True
    )
    # The page has always sent Australia/Sydney.
    unsaved = client.post("/scheduler/configuration/load", json={"center_code": centre}).json()
    assert unsaved == {"center_time_zone": CENTRES[centre][0], "configuration": None}
    for _ in range(2):  # create, then update
        response = client.post("/scheduler/configuration", json={
            "center_code": centre, "scheduler_enabled": True, "run_time": "18:00",
            "timezone": "Australia/Sydney", **settings,
        })
        assert response.status_code == 200, response.text
        db.expire_all()
        saved = db.query(main.SchedulerConfiguration).filter_by(center_code=centre).one()
        assert saved.timezone == CENTRES[centre][0]
    loaded = client.post("/scheduler/configuration/load", json={"center_code": centre}).json()
    assert loaded["configuration"]["timezone"] == CENTRES[centre][0]


@each_centre
def test_notifications_name_the_timezone_of_the_centre(main, db, client, centre):
    body = get(client, "/notifications", center_code=centre)
    assert body["center_time_zone"] == CENTRES[centre][0]


def test_automatic_scheduler_ignores_an_old_sydney_setting(main, db):
    """A Dallas centre whose settings were saved as Sydney runs on Dallas time."""
    db.add(main.SchedulerConfiguration(
        center_code="DAL", scheduler_enabled=False, run_time=time(18, 0),
        timezone="Australia/Sydney",
    ))
    db.commit()
    with mock.patch.object(main, "homework_support_scheduler_job") as job, \
            mock.patch.object(main, "parent_teacher_interview_reminder_scheduler_job"):
        main.scheduler_job()
    local_times = {
        call.kwargs["center_code"]: call.kwargs["local_now"] for call in job.call_args_list
    }
    assert str(local_times["DAL"].tzinfo) == "America/Chicago"
