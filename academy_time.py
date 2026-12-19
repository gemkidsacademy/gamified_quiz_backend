"""Academy-local time helpers.

The server (Railway) runs in UTC, but every Gem Kids Academy centre is in
Sydney. Python's date.today() / datetime.now() return the *server's* time,
so between midnight and ~11am Sydney time they still report "yesterday".
Any rule that depends on "today" or "now" for the academy must use these
helpers instead.
"""
from datetime import date, datetime, time
import os
from typing import Optional
from zoneinfo import ZoneInfo

ACADEMY_TZ = ZoneInfo(os.getenv("ACADEMY_TIMEZONE", "Australia/Sydney"))


def academy_now() -> datetime:
    """Current wall-clock time in the academy's timezone (naive, like DB times)."""
    return datetime.now(ACADEMY_TZ).replace(tzinfo=None)


def academy_today() -> date:
    """Today's date in the academy's timezone."""
    return academy_now().date()


def interview_has_started(
    event_date: date,
    start_time: Optional[time],
    now: Optional[datetime] = None,
) -> bool:
    """True when an interview slot on event_date starting at start_time has
    already begun (academy time). With no start_time, only the date is used:
    a past date counts as started, today or later does not."""
    now = now or academy_now()
    if event_date < now.date():
        return True
    if event_date > now.date() or start_time is None:
        return False
    return datetime.combine(event_date, start_time) <= now
