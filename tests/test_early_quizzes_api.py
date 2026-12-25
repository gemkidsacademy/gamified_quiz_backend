"""Quizzes made two days early: when they are made and when students see them.

Runs the real app against PostgreSQL, like test_center_dates_api.py.
"""
import threading
from datetime import date, datetime, timezone
from unittest import mock

import pytest

from fake_quiz_ai import FakeAI, sums
from test_center_dates_api import at, client, db, main  # noqa: F401  (fixtures)


@pytest.fixture(autouse=True)
def no_claude_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def term(main, db):  # noqa: F811
    """Saturday 19 Dec is day 1. One class on Mondays, and one on Saturdays."""
    term = main.AcademicTerm(
        center_code="SYD", term_name="Term 1", start_date=date(2026, 12, 19),
        end_date=date(2027, 1, 29), number_of_weeks=6, is_active=True,
    )
    db.add(term)
    db.flush()
    same = dict(center_code="SYD", term_id=term.id, term_name="Term 1")
    for category, day in (("oc", "Monday"), ("selective", "Saturday")):
        chosen = dict(category=category, class_year="Year 5", class_day=day)
        db.add(main.ClassConfiguration(**same, **chosen))
        for week in (1, 2):
            db.add(main.SessionTopic(**same, **chosen, session=week, topic="Sums"))
    db.add(main.ActivityType(**same, activity_name="Mini Quiz", is_enabled=True))
    db.query(main.Student).filter_by(student_id="SYD_oc").update({"class_day": "Monday"})
    db.commit()
    return term


@pytest.fixture
def on():
    """Moves the clock to 10 am in Sydney on a day of December."""
    patches = []

    def move(day):
        while patches:
            patches.pop().stop()
        patches.append(at(datetime(2026, 12, day - 1, 23, 0, tzinfo=timezone.utc)))

    yield move
    while patches:
        patches.pop().stop()


def scheduler_tick(main, db, day, ai=None):  # noqa: F811
    """The minute the centre's scheduler is set to, on that day."""
    db.query(main.SchedulerConfiguration).delete()
    db.add(main.SchedulerConfiguration(
        center_code="SYD", scheduler_enabled=True, timezone="Australia/Sydney",
        run_time=datetime(2026, 1, 1, 10, 0).time(),
    ))
    db.commit()
    moment = datetime(2026, 12, day - 1, 23, 0, tzinfo=timezone.utc)
    before = set(threading.enumerate())
    with mock.patch.object(main, "datetime", wraps=datetime) as clock, \
            mock.patch.object(main, "client", ai or FakeAI(sums(7))), \
            mock.patch.object(main, "homework_support_scheduler_job"):
        clock.now = lambda tz=None: moment.astimezone(tz)
        main.scheduler_job()
        for thread in set(threading.enumerate()) - before:
            thread._started.wait(5)  # listed a moment before it can be joined
            thread.join(timeout=60)
    db.expire_all()
    return sorted((q.class_day, q.session) for q in db.query(main.GeneratedGamifiedQuiz))


def test_quizzes_are_made_two_days_before_the_class(main, db, term, on):  # noqa: F811
    on(17)
    assert scheduler_tick(main, db, 17) == [("Saturday", 1)]  # two days before the term
    on(19)
    assert scheduler_tick(main, db, 19) == [("Monday", 1), ("Saturday", 1)]
    on(24)
    assert scheduler_tick(main, db, 24)[-1] == ("Saturday", 2)


def test_class_days_come_from_the_class_list(client, main, db, term, on):  # noqa: F811
    """Nobody ticks days: a class added to the list is enough."""
    def last_log():
        return db.query(main.SchedulerRunLog).filter_by(center_code="SYD").order_by(
            main.SchedulerRunLog.id.desc()).first()

    def shown():
        return client.post("/scheduler/configuration/load", json={"center_code": "SYD"}).json()["class_days"]

    on(22)
    assert scheduler_tick(main, db, 22) == [] and last_log().status == "SKIPPED"
    assert shown() == ["Monday", "Saturday"]
    same = dict(center_code="SYD", term_id=term.id, term_name="Term 1", category="oc",
                class_year="Year 6", class_day="Thursday")
    db.add(main.ClassConfiguration(**same))
    db.add(main.SessionTopic(**same, session=1, topic="Sums"))
    db.commit()
    assert scheduler_tick(main, db, 22) == [("Thursday", 1)]
    assert shown() == ["Monday", "Thursday", "Saturday"]
    db.query(main.AcademicTerm).update({"is_active": False})
    db.commit()
    scheduler_tick(main, db, 22)
    assert last_log().message == "No active academic term." and shown() == []


def test_a_quiz_that_failed_is_tried_again_the_next_day_and_then_left(main, db, term, on):  # noqa: F811
    on(17)
    assert scheduler_tick(main, db, 17, ai=FakeAI([])) == []
    on(18)
    assert scheduler_tick(main, db, 18) == [("Saturday", 1)]
    on(19)
    scheduler_tick(main, db, 19)
    saturday_runs = db.query(main.SchedulerRun).filter_by(run_date=date(2026, 12, 19)).all()
    assert [run.status for run in saturday_runs] == ["failed", "success"]


@pytest.mark.parametrize("who", [
    ("student", {"student_id": "SYD_oc"}), ("parent", {"parent_email": "family@example.com"}),
])
def test_the_quiz_opens_on_the_class_day(client, main, db, term, on, who):  # noqa: F811
    db.query(main.Student).filter_by(student_id="SYD_oc").update(
        {"parent_email": "family@example.com"})
    db.commit()
    on(19)
    scheduler_tick(main, db, 19)
    kind, body = who

    def fetch():
        return client.post(f"/{kind}/current-gamified-quiz", json=body)

    on(20)
    early = fetch()
    assert early.status_code == 404 and "opens on Monday" in early.json()["detail"]
    assert db.query(main.StudentGamifiedQuizAttempt).count() == 0
    for day in (21, 25):  # the class day, and the last day of that week
        on(day)
        assert len(fetch().json()["questions"]) == 5
    on(26)
    assert fetch().status_code == 404


def test_next_weeks_quiz_does_not_replace_this_weeks(client, main, db, term, on, monkeypatch):  # noqa: F811
    on(19)
    scheduler_tick(main, db, 19)
    on(24)
    scheduler_tick(main, db, 24)
    first, second = db.query(main.GeneratedGamifiedQuiz).filter_by(
        class_day="Saturday").order_by(main.GeneratedGamifiedQuiz.session)
    client.post("/student/current-gamified-quiz", json={"student_id": "SYD_selective"})
    attempt = db.query(main.StudentGamifiedQuizAttempt).one()
    assert (attempt.generated_quiz_id, attempt.session) == (first.id, 1)
    # Staff get the one that needs checking.
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    shown = client.get("/gamified-quiz/manage", params={
        "center_code": "SYD", "category": "selective", "class_year": "Year 5", "class_day": "Saturday",
    }, headers={"Authorization": f"Bearer {main.issue_token('teacher', 't', 'TEACHER', 'SYD')}"})
    assert shown.json()["id"] == second.id


def test_a_quiz_remade_by_hand_before_the_class_is_the_next_one(client, main, db, term, on, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    db.add(main.CenterTeacher(
        username="t", password="p", full_name="Teacher", center_code="SYD"))
    db.commit()
    on(24)
    with mock.patch.object(main, "client", FakeAI(sums(7))):
        response = client.post(
            "/admin/gamified/generate-quiz",
            json=dict(category="selective", class_year="Year 5", class_day="Saturday",
                      activity_type="Mini Quiz", topic="Sums"),
            headers={"Authorization": f"Bearer {main.issue_token('teacher', 't', 'TEACHER', 'SYD')}"},
        )
    assert response.status_code == 200, response.text
    assert db.query(main.GeneratedGamifiedQuiz).one().session == 2


def test_failing_reminders_do_not_stop_the_quizzes(main, db, term, on):  # noqa: F811
    on(17)
    with mock.patch.object(main, "parent_teacher_interview_reminder_scheduler_job", side_effect=OSError):
        assert scheduler_tick(main, db, 17) == [("Saturday", 1)]
