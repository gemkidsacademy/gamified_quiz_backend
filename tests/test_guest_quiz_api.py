"""Guests can take the newest quiz on any day, not only on its class day."""
from contextlib import contextmanager
from datetime import date, datetime, timezone

import pytest

from test_center_dates_api import at, client, db, main  # noqa: F401  (fixtures)

WHO = {"contact": "guest@example.com", "category": "Foundational", "class_year": "Year 5"}


def questions(name, checked=True):
    note = {"explanation": ""} if checked else {}
    return [{"category": "Sums", "prompt": f"{name} {n}?", "options": ["A) 1", "B) 2"],
             "answer": "A) 1", **note} for n in (1, 2)]


@pytest.fixture
def add_quiz(main, db):  # noqa: F811
    """Marsden Park's term starts on Saturday 19 December."""
    db.add(main.Center(center_code="MP001", center_name="MP", time_zone="Australia/Sydney"))
    db.add(main.GuestUser(full_name="Guest", contact_method="email", **WHO))
    term = main.AcademicTerm(
        center_code="MP001", term_name="Term 1", start_date=date(2026, 12, 19),
        end_date=date(2027, 1, 29), number_of_weeks=6, is_active=True,
    )
    db.add(term)
    db.commit()

    def add(name, session, day="Saturday", year="Year 5", center="MP001", checked=True):
        db.add(main.GeneratedGamifiedQuiz(
            center_code=center, term_id=term.id, term_name="Term 1", category="Foundational",
            class_year=year, class_day=day, session=session, activity_type="Mini Quiz",
            topic=name, quiz_json={"quiz_title": name, "instructions": "", "questions": questions(name, checked)},
        ))
        db.commit()
    return add


@contextmanager
def on(month, day, year=2026):
    """10 am in Sydney."""
    clock = at(datetime(year, month, day - 1, 23, 0, tzinfo=timezone.utc))
    try:
        yield
    finally:
        clock.stop()


def fetch(client):  # noqa: F811
    return client.post("/guest/current-gamified-quiz", json=WHO)


def answer(client, number):  # noqa: F811
    return client.post("/guest/submit-quiz-answer", json={
        "contact": WHO["contact"], "question_index": number, "selected_option": "A) 1"})


def test_the_newest_open_quiz_is_offered_on_any_day(client, add_quiz):  # noqa: F811
    add_quiz("first", 1)
    add_quiz("monday", 1, day="Monday")
    add_quiz("second", 2)
    add_quiz("other year", 1, year="Year 4")
    add_quiz("other centre", 3, center="SYD")
    for month, day, year, title in (
        (12, 20, 2026, "first"), (12, 22, 2026, "monday"), (12, 26, 2026, "second"),
        (3, 2, 2027, "second"),  # after the term
    ):
        with on(month, day, year):
            assert fetch(client).json()["quiz_title"] == title
    with on(12, 20):
        assert client.get("/guest/login-options").json() == [
            {"category": "Foundational", "class_year": "Year 4"},
            {"category": "Foundational", "class_year": "Year 5"},
        ]


def test_quizzes_from_before_the_checks_are_not_offered(client, add_quiz):  # noqa: F811
    add_quiz("old", 1, checked=False)
    with on(12, 20):
        assert client.get("/guest/login-options").json() == []
        assert fetch(client).status_code == 404


def test_a_guest_can_finish_a_quiz_after_a_newer_one_opens(client, add_quiz):  # noqa: F811
    add_quiz("first", 1)
    add_quiz("monday", 1, day="Monday")
    with on(12, 20):
        assert answer(client, 0).status_code == 404  # not opened yet
        assert fetch(client).status_code == 200
        assert answer(client, 0).json()["answered_questions"] == 1
    with on(12, 21):
        last = answer(client, 1).json()
        assert last["completed"] and last["review"][1]["prompt"] == "first 2?"
        assert fetch(client).json()["quiz_title"] == "monday"
