"""Centre-local time helpers.

The server (Railway) runs in UTC, but each Gem Kids Academy centre has its
own timezone (Center.time_zone, e.g. "Australia/Sydney",
"Australia/Melbourne", "America/Chicago"). Python's date.today() /
datetime.now() return the *server's* time, so any rule that depends on
"today" or "now" at a centre must use these helpers with that centre's
timezone instead.
"""
from datetime import date, datetime, time, timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import DateTime, cast, func

DEFAULT_TIMEZONE = "Australia/Sydney"


def resolve_timezone(tz_name: Optional[str]) -> ZoneInfo:
    """ZoneInfo for tz_name, falling back to DEFAULT_TIMEZONE when it is
    empty or not a valid IANA name."""
    if tz_name:
        try:
            return ZoneInfo(tz_name.strip())
        except (ZoneInfoNotFoundError, ValueError):
            print(f"[TIMEZONE] Unknown timezone {tz_name!r}, using {DEFAULT_TIMEZONE}")
    return ZoneInfo(DEFAULT_TIMEZONE)


def local_now(tz_name: Optional[str]) -> datetime:
    """Current wall-clock time in tz_name (naive, like the DB's date/time columns)."""
    return datetime.now(resolve_timezone(tz_name)).replace(tzinfo=None)


def local_today(tz_name: Optional[str]) -> date:
    """Today's date in tz_name."""
    return local_now(tz_name).date()


def to_local(moment: datetime, tz_name: Optional[str]) -> datetime:
    """A stored timestamp as an aware datetime in tz_name. Timestamps without
    a timezone are UTC, because that is how the server writes them."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(resolve_timezone(tz_name))


def local_date(moment: datetime, tz_name: Optional[str]) -> date:
    """The calendar date in tz_name of a stored timestamp. Use this instead
    of moment.date(), which gives the UTC date."""
    return to_local(moment, tz_name).date()


def sql_local_date(column, tz_name: Optional[str]):
    """SQL version of local_date, for queries. Use this instead of
    func.date(column), which gives the UTC date.

    The cast makes PostgreSQL read a column without a timezone as UTC (the
    database's own timezone) and leaves a timestamptz column unchanged."""
    return func.date(
        func.timezone(
            resolve_timezone(tz_name).key,
            cast(column, DateTime(timezone=True)),
        )
    )


def interview_has_started(
    event_date: date,
    start_time: Optional[time],
    now: datetime,
) -> bool:
    """True when an interview slot on event_date starting at start_time has
    already begun, given `now` in the centre's local time. With no
    start_time, only the date is used: a past date counts as started,
    today or later does not."""
    if event_date < now.date():
        return True
    if event_date > now.date() or start_time is None:
        return False
    return datetime.combine(event_date, start_time) <= now
