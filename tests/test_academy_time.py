"""Tests for academy_time.py. Run with:  pytest tests/test_academy_time.py"""
import os
import sys
from datetime import date, datetime, time
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import academy_time  # noqa: E402
from academy_time import interview_has_started  # noqa: E402

EVENT_DAY = date(2026, 12, 19)


def test_academy_today_is_sydney_not_utc():
    # 2026-12-19 14:33 UTC is 2026-12-20 01:33 in Sydney (AEDT, UTC+11).
    utc_moment = datetime(2026, 12, 19, 14, 33, tzinfo=academy_time.ZoneInfo("UTC"))
    with mock.patch.object(academy_time, "datetime", wraps=datetime) as fake:
        fake.now = lambda tz=None: utc_moment.astimezone(tz)
        assert academy_time.academy_today() == date(2026, 12, 20)


def test_past_event_day_is_locked():
    now = datetime(2026, 12, 20, 1, 33)
    assert interview_has_started(EVENT_DAY, time(15, 45), now)
    assert interview_has_started(EVENT_DAY, None, now)


def test_same_day_before_slot_is_open():
    now = datetime(2026, 12, 19, 15, 0)
    assert not interview_has_started(EVENT_DAY, time(15, 45), now)


def test_same_day_after_slot_start_is_locked():
    now = datetime(2026, 12, 19, 15, 45)
    assert interview_has_started(EVENT_DAY, time(15, 45), now)


def test_same_day_without_time_is_open():
    now = datetime(2026, 12, 19, 23, 59)
    assert not interview_has_started(EVENT_DAY, None, now)


def test_future_event_is_open():
    now = datetime(2026, 12, 18, 16, 0)
    assert not interview_has_started(EVENT_DAY, time(9, 0), now)
