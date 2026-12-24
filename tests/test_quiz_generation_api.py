"""Quizzes from the scheduler and from Generate Quiz, as students get them.

Runs the real app against PostgreSQL, like test_center_dates_api.py.
"""
import threading
from datetime import date, datetime
from unittest import mock

import pytest

from fake_quiz_ai import FakeAI, question, sums
from test_center_dates_api import (  # noqa: F401  (fixtures)
    client, db, main, saturday_morning,
)

WRONG = question("How much faster is 60 km/h than 20 km/h?", "30", "40", "50", "20", right=["40"])


@pytest.fixture(autouse=True)
def no_claude_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def term(main, db):  # noqa: F811
    """Two Saturday classes at the Sydney centre, with topics for week 1."""
    term = main.AcademicTerm(
        center_code="SYD", term_name="Term 1", start_date=date(2026, 12, 19),
        end_date=date(2027, 1, 29), number_of_weeks=6, is_active=True,
    )
    db.add(term)
    db.flush()
    same = dict(center_code="SYD", term_id=term.id, term_name="Term 1")
    for category in ("naplan", "selective"):
        chosen = dict(category=category, class_year="Year 5", class_day="Saturday")
        db.add(main.ClassConfiguration(**same, **chosen))
        db.add(main.SessionTopic(**same, **chosen, session=1, topic="Sums"))
    db.add(main.ActivityType(**same, activity_name="Mini Quiz", is_enabled=True))
    db.commit()


def run_week(main, db, ai):  # noqa: F811
    with mock.patch.object(main, "client", ai):
        return main.generate_weekly_quizzes(center_code="SYD", db=db)


def test_a_student_can_take_a_scheduled_quiz_and_get_full_marks(
    client, main, db, term, saturday_morning,  # noqa: F811
):
    result = run_week(main, db, FakeAI([WRONG] + sums(6)))
    assert result["generated_quizzes"] == 2

    who = {"student_id": "SYD_selective"}
    quiz = client.post("/student/current-gamified-quiz", json=who).json()
    assert len(quiz["questions"]) == 5
    assert WRONG.raw["prompt"] not in [q["prompt"] for q in quiz["questions"]]
    for number, q in enumerate(quiz["questions"]):
        total = str(eval(q["prompt"][len("What is "):-1]))
        right = next(o for o in q["options"] if o[3:] == total)
        last = client.post("/student/submit-quiz-answer", json={
            **who, "question_index": number, "selected_option": right,
        }).json()
        assert last["correct"]
    assert (last["completed"], last["current_score"], last["total_questions"]) == (True, 5, 5)


def test_a_quiz_that_fails_the_checks_is_not_saved(client, main, db, term, saturday_morning):  # noqa: F811
    result = run_week(main, db, FakeAI([WRONG]))
    assert (result["generated_quizzes"], result["failed_generations"]) == (0, 2)
    assert db.query(main.GeneratedGamifiedQuiz).count() == 0
    detail = db.query(main.SchedulerRunDetail).first()
    assert detail.status == "failed" and "0 of 5 questions passed" in detail.message


def test_finished_quizzes_stay_when_a_run_is_cut_short(main, db, term, saturday_morning):  # noqa: F811
    real = main.quiz_generator.generate_quiz
    calls = []

    def stop_at_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    with mock.patch.object(main.quiz_generator, "generate_quiz", stop_at_second):
        with pytest.raises(KeyboardInterrupt):
            run_week(main, db, FakeAI(sums(7)))
    db.rollback()
    assert db.query(main.GeneratedGamifiedQuiz).count() == 1


def test_slow_quiz_writing_does_not_hold_up_the_other_centres(main, db):  # noqa: F811
    for centre in ("SYD", "MEL"):
        now = datetime.now(main.center_zone(db, centre))
        days = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
        db.add(main.SchedulerConfiguration(
            center_code=centre, scheduler_enabled=True, run_time=now.time().replace(second=0),
            timezone="Australia/Sydney", **dict.fromkeys(days, True),
        ))
    db.commit()

    both_running = threading.Barrier(2, timeout=20)
    done = []

    def slow(center_code, **_):
        both_running.wait()  # passes only if the two centres run side by side
        done.append(center_code)

    before = set(threading.enumerate())
    with mock.patch.object(main, "generate_weekly_quizzes", slow), \
            mock.patch.object(main, "homework_support_scheduler_job"), \
            mock.patch.object(main, "parent_teacher_interview_reminder_scheduler_job"):
        main.scheduler_job()
        for thread in set(threading.enumerate()) - before:
            thread.join(timeout=30)
    assert sorted(done) == ["MEL", "SYD"]
    db.expire_all()
    logs = db.query(main.SchedulerRunLog).filter_by(status="SUCCESS").all()
    assert sorted(log.center_code for log in logs) == ["MEL", "SYD"]
    assert all(log.run_completed_at for log in logs)
