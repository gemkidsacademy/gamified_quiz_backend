"""Which class date a gamified quiz belongs to.

A term's sessions are weeks counted from its start date, which can be any day.
Quizzes are made LEAD_DAYS before the class so that the teacher has time to
check them, and students can open them from the day of the class.
"""
from datetime import date, timedelta
from typing import Iterable, List, Optional

LEAD_DAYS = 2

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def class_date(term_start: date, class_day: Optional[str], session: int) -> Optional[date]:
    """The date of a class in a session, or None if class_day is not a weekday."""
    day = (class_day or "").strip().lower()
    if day not in WEEKDAYS:
        return None
    first = (WEEKDAYS.index(day) - term_start.weekday()) % 7
    return term_start + timedelta(days=first, weeks=session - 1)


def date_to_prepare(term, class_day: Optional[str], today: date) -> date:
    """The date whose quiz staff mean when they make one by hand today: the
    next class if it is at most LEAD_DAYS away, otherwise this week's."""
    for ahead in range(LEAD_DAYS + 1):
        day = today + timedelta(days=ahead)
        if (
            WEEKDAYS[day.weekday()] == (class_day or "").strip().lower()
            and term.start_date <= day <= term.end_date
            and (day - term.start_date).days // 7 < term.number_of_weeks
        ):
            return day
    return today


def dates_to_run(term, class_days: Iterable[str], today: date) -> List[date]:
    """The class dates to make quizzes for in today's scheduler run, today
    first. class_days are the weekdays of the centre's classes this term.
    Today and tomorrow are there to retry quizzes that could not be made
    earlier."""
    wanted = {(day or "").strip().lower() for day in class_days}
    days = [today + timedelta(days=ahead) for ahead in range(LEAD_DAYS + 1)]
    return [
        day for day in days
        if WEEKDAYS[day.weekday()] in wanted and term.start_date <= day <= term.end_date
    ]
