"""Quizzes are made two days before the class and open on the class day."""
from datetime import date
from types import SimpleNamespace

import pytest

import quiz_dates

# 19 Dec 2026 is a Saturday.
TERM = SimpleNamespace(start_date=date(2026, 12, 19), end_date=date(2027, 1, 29), number_of_weeks=6)


@pytest.mark.parametrize("day, session, expected", [
    ("Saturday", 1, date(2026, 12, 19)),
    ("Monday", 1, date(2026, 12, 21)),
    (" friday ", 1, date(2026, 12, 25)),
    ("Saturday", 2, date(2026, 12, 26)),
    ("Weekend", 1, None),
    (None, 1, None),
])
def test_class_date(day, session, expected):
    assert quiz_dates.class_date(TERM.start_date, day, session) == expected


@pytest.mark.parametrize("today, day, expected", [
    (date(2026, 12, 17), "Saturday", date(2026, 12, 19)),  # before the term starts
    (date(2026, 12, 24), "Saturday", date(2026, 12, 26)),  # next week's quiz
    (date(2026, 12, 26), "Saturday", date(2026, 12, 26)),
    (date(2026, 12, 28), "Saturday", date(2026, 12, 28)),  # the class was two days ago
    (date(2027, 1, 28), "Saturday", date(2027, 1, 28)),  # the term ends before the class
])
def test_a_quiz_made_by_hand_is_for_the_next_class(today, day, expected):
    assert quiz_dates.date_to_prepare(TERM, day, today) == expected


def test_a_run_makes_the_quizzes_of_class_days_up_to_two_days_ahead():
    days = ["Saturday", "Monday", None]
    assert quiz_dates.dates_to_run(TERM, days, date(2026, 12, 19)) == [date(2026, 12, 19), date(2026, 12, 21)]
    assert quiz_dates.dates_to_run(TERM, days, date(2026, 12, 17)) == [date(2026, 12, 19)]
    assert quiz_dates.dates_to_run(TERM, days, date(2026, 12, 22)) == []
    assert quiz_dates.dates_to_run(TERM, days, date(2027, 1, 28)) == []  # after the term
