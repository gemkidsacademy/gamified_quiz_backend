"""Tests for academy_time.py. Run with:  pytest tests/test_academy_time.py"""
import os
import sys
from datetime import date, datetime, time, timezone
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import academy_time  # noqa: E402
from academy_time import interview_has_started  # noqa: E402

EVENT_DAY = date(2026, 12, 19)
# The moment of the original bug report: 14:33 UTC on 19 Dec 2026.
REPORT_MOMENT = datetime(2026, 12, 19, 14, 33, tzinfo=timezone.utc)


def today_at_report_moment(tz_name):
    with mock.patch.object(academy_time, "datetime", wraps=datetime) as fake:
        fake.now = lambda tz=None: REPORT_MOMENT.astimezone(tz)
        return academy_time.local_today(tz_name)


def test_sydney_is_already_the_next_day():
    assert today_at_report_moment("Australia/Sydney") == date(2026, 12, 20)


def test_melbourne_uses_its_own_zone():
    assert today_at_report_moment("Australia/Melbourne") == date(2026, 12, 20)


def test_dallas_is_still_the_same_day():
    # 14:33 UTC is 08:33 in Dallas (CST, UTC-6).
    assert today_at_report_moment("America/Chicago") == date(2026, 12, 19)


def test_missing_or_bad_timezone_falls_back_to_sydney():
    assert today_at_report_moment(None) == date(2026, 12, 20)
    assert today_at_report_moment("Not/AZone") == date(2026, 12, 20)


def test_past_event_day_is_locked():
    now = datetime(2026, 12, 20, 1, 33)
    assert interview_has_started(EVENT_DAY, time(15, 45), now)
    assert interview_has_started(EVENT_DAY, None, now)


def test_same_day_before_slot_is_open():
    assert not interview_has_started(EVENT_DAY, time(15, 45), datetime(2026, 12, 19, 15, 0))


def test_same_day_after_slot_start_is_locked():
    assert interview_has_started(EVENT_DAY, time(15, 45), datetime(2026, 12, 19, 15, 45))


def test_same_day_without_time_is_open():
    assert not interview_has_started(EVENT_DAY, None, datetime(2026, 12, 19, 23, 59))


def test_future_event_is_open():
    assert not interview_has_started(EVENT_DAY, time(9, 0), datetime(2026, 12, 18, 16, 0))
