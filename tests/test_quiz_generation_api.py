"""Quizzes from the scheduler and from Generate Quiz, as students get them.

Runs the real app against PostgreSQL, like test_center_dates_api.py.
"""
import threading
from datetime import date, datetime, timedelta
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


# How a student, a parent and a guest reach the same kind of quiz.
READERS = {
    "student": {"student_id": "SYD_selective"},
    "parent": {"parent_email": "family@example.com"},
    "guest": {"contact": "guest@example.com", "category": "selective", "class_year": "Year 5"},
}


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
        term = main.AcademicTerm(
            center_code=centre, term_name="T", start_date=now.date(),
            end_date=now.date() + timedelta(days=30), number_of_weeks=4, is_active=True)
        db.add(term)
        db.flush()
        db.add(main.ClassConfiguration(
            center_code=centre, term_id=term.id, term_name="T", category="oc",
            class_year="Year 5", class_day=now.strftime("%A")))
        db.add(main.SchedulerConfiguration(
            center_code=centre, scheduler_enabled=True, run_time=now.time().replace(second=0),
            timezone="Australia/Sydney",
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
    assert set(done) == {"MEL", "SYD"}
    db.expire_all()
    logs = db.query(main.SchedulerRunLog).filter_by(status="SUCCESS").all()
    assert sorted(log.center_code for log in logs) == ["MEL", "SYD"]
    assert all(log.run_completed_at for log in logs)


@pytest.mark.parametrize("reader", READERS)
def test_answers_and_explanations_arrive_only_at_the_end(
    client, main, db, term, saturday_morning, reader,  # noqa: F811
):
    run_week(main, db, FakeAI(sums(7), bad_notes={2: "wrong"}))
    db.query(main.Student).filter_by(student_id="SYD_selective").update(
        {"parent_email": "family@example.com"})
    db.commit()
    if reader == "guest":  # guests take the quizzes of centre MP001
        db.add(main.Center(center_code="MP001", center_name="MP", time_zone="Australia/Sydney"))
        db.add(main.GuestUser(
            contact="guest@example.com", full_name="Guest", contact_method="email",
            category="selective", class_year="Year 5",
        ))
        db.flush()
        for table in (main.AcademicTerm, main.GeneratedGamifiedQuiz):
            db.query(table).update({"center_code": "MP001"})
        db.commit()

    who = READERS[reader]

    def fetch():
        response = client.post(f"/{reader}/current-gamified-quiz", json=who)
        assert response.status_code == 200, response.text
        return response.json()

    def answer(number, option):
        return client.post(f"/{reader}/submit-quiz-answer", json={
            **who, "question_index": number, "selected_option": option,
        })

    quiz = fetch()
    assert set(quiz) == {"quiz_title", "instructions", "questions"}
    for q in quiz["questions"]:
        assert set(q) == {"category", "prompt", "options"}

    right = [q["answer"] for q in db.query(main.GeneratedGamifiedQuiz).filter_by(
        category="selective").one().quiz_json["questions"]]
    wrong = next(o for o in quiz["questions"][4]["options"] if o != right[4])
    # The first is answered twice, as after a page reload. It counts once.
    for number, option in [(0, right[0]), (0, right[0]), (1, right[1]), (2, right[2]), (3, right[3])]:
        reply = answer(number, option).json()
        assert reply == {
            "completed": False, "answered_questions": number + 1, "total_questions": 5,
            "message": "Answer saved.",
        }
    assert answer(-1, wrong).status_code == answer(5, wrong).status_code == 400
    assert set(fetch()["questions"][0]) == {"category", "prompt", "options"}

    last = answer(4, wrong).json()
    assert (last["completed"], last["current_score"], last["total_questions"]) == (True, 4, 5)
    assert [r["correct_answer"] for r in last["review"]] == right
    assert [r["is_correct"] for r in last["review"]] == [True] * 4 + [False]
    # The note that failed its check is left out.
    assert [r["explanation"] for r in last["review"]] == [
        "Because of rule 1.", "", "Because of rule 3.", "Because of rule 4.", "Because of rule 5.",
    ]
    again = fetch()
    assert again["already_attempted"] and again["review"] == last["review"]
    assert answer(4, right[4]).status_code == 400


def test_a_quiz_saved_before_explanations_still_has_a_review():
    import quiz_delivery

    old = {"questions": [{"prompt": "1 + 1?", "options": ["A) 2", "B) 3"], "answer": "A) 2"}]}
    assert quiz_delivery.review(old, {"0": "A) 2"}) == [{
        "question_number": 1, "prompt": "1 + 1?", "selected_option": "A) 2",
        "correct_answer": "A) 2", "is_correct": True, "explanation": "",
    }]


def test_the_leaderboard_copes_with_an_attempt_without_a_time(client, main, db, term, saturday_morning):  # noqa: F811
    run_week(main, db, FakeAI(sums(7)))
    quiz = db.query(main.GeneratedGamifiedQuiz).filter_by(category="selective").one()
    same = dict(
        center_code="SYD", category="selective", class_year="Year 5", class_day="Saturday",
        term_id=quiz.term_id,
    )
    db.add(main.StudentGamifiedQuizAttempt(
        **same, student_id="SYD_selective", generated_quiz_id=quiz.id, session=1,
        current_score=4, total_questions=5, answers_json={}, is_completed=True,
        started_at=datetime(2026, 12, 19),
    ))
    db.commit()
    rows = main.load_leaderboard(mock.Mock(**same, session=None), db)
    assert [(r["current_score"], r["time_taken_seconds"]) for r in rows] == [(4, 0)]


def test_only_staff_see_a_quiz_with_its_answers(client, main, db, term, saturday_morning, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    run_week(main, db, FakeAI(sums(7)))
    quiz = db.query(main.GeneratedGamifiedQuiz).filter_by(category="selective").one()
    chosen = dict(center_code="SYD", category="selective", class_year="Year 5", class_day="Saturday")

    def statuses(kind):
        headers = {"Authorization": f"Bearer {main.issue_token(kind, 'x')}"} if kind else {}
        return {
            client.get("/gamified-quiz/manage", params=chosen, headers=headers).status_code,
            client.get("/gamified-quiz/latest", params=chosen, headers=headers).status_code,
            client.put(f"/gamified-quiz/{quiz.id}", params={"center_code": "SYD"},
                       json=quiz.quiz_json, headers=headers).status_code,
        }

    assert statuses(None) == statuses("student") == statuses("parent") == {401}
    assert statuses("teacher") == statuses("admin") == {200}
    assert client.post("/student/submit-quiz-answer-old", json={}).status_code == 404
