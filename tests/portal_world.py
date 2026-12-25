"""The made-up centres, staff and families used by the login and portal tests."""
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest import mock

import pytest

SECRET = "test-secret-please-change-0123456789abcdef"

# 10:00 on Wednesday 10 February 2027 in Sydney and Melbourne, in week 2 of
# a term that starts on Monday 1 February.
NOW = datetime(2027, 2, 9, 23, 0, tzinfo=timezone.utc)

AMY, BEN, GONE, MIA = "SYD_amy", "SYD_ben", "SYD_gone", "MEL_mia"


def parent_of(student_id):
    return f"parent.{student_id.lower()}@example.com"


def set_mode(monkeypatch, value):
    import auth

    monkeypatch.setenv("AUTH_TOKEN_SECRET", SECRET)
    monkeypatch.setenv("AUTH_MODE", value)
    auth._audit_counts.clear()
    auth._not_allowed_counts.clear()


class GapStillOpen(Exception):
    pass


def known_gap(reason):
    """Marks a test that describes how the app should behave but doesn't yet.
    Once it does, the run fails until the mark is taken off.

    The steps that fail today go in `with gap_here():`, so that a failure
    anywhere else in the test is still reported."""
    return pytest.mark.xfail(reason=reason, strict=True, raises=GapStillOpen)


@contextmanager
def gap_here():
    try:
        yield
    except AssertionError as error:
        raise GapStillOpen(str(error)) from error


def add_people(main, db):
    """Two centres with an admin and a teacher each. Sydney has two active
    students and one who has left; Melbourne has one student."""
    tables = ", ".join(f'"{t.name}"' for t in main.Base.metadata.sorted_tables)
    db.execute(main.text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    for code, zone in (("SYD", "Australia/Sydney"), ("MEL", "Australia/Melbourne")):
        db.add(main.Center(center_code=code, center_name=f"{code} centre", time_zone=zone))
        db.add(main.AdminUser(
            username=f"{code}_admin", password=f"{code}-admin-pw", full_name=f"{code} Admin",
            role="CENTER_ADMIN", center_code=code, email=f"{code.lower()}.admin@example.com",
        ))
        db.add(main.CenterTeacher(
            username=f"{code}_teacher", password=f"{code}-teacher-pw",
            full_name=f"{code} Teacher", center_code=code,
            email=f"{code.lower()}.teacher@example.com",
        ))
        db.add(main.Class(center_code=code, class_name="selective"))
        db.add(main.ClassYearExamModule(
            center_code=code, class_name="selective", year_name="Year 5",
        ))
    for number, student_id in enumerate((AMY, BEN, GONE, MIA), start=1):
        code = student_id[:3]
        db.add(main.Student(
            id=str(number), student_id=student_id, password=f"{student_id}-pw",
            name=f"{student_id} Name", parent_email=parent_of(student_id),
            class_name="selective", class_day="Saturday", student_year="Year 5",
            center_code=code, center_name=f"{code} centre", is_active=student_id != GONE,
        ))
    db.commit()


@contextmanager
def clock_at(main, moment):
    """Freezes the clock for the app. The endpoints read the time both through
    academy_time and directly in main.py."""
    import academy_time

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)

    with mock.patch.object(academy_time, "datetime", FrozenDatetime), \
            mock.patch.object(main, "datetime", FrozenDatetime):
        yield


class Visitor:
    """Someone using one of the websites. After a login it sends the token
    with every request, as authToken.js does on the websites."""

    def __init__(self, client):
        self.client = client
        self.headers = {}
        self.account = None

    def request(self, method, url, expect=200, **kwargs):
        response = self.client.request(method, url, headers=self.headers, **kwargs)
        assert response.status_code == expect, (
            f"{method} {url}: {response.status_code} {response.text}"
        )
        return response.json()

    def get(self, url, expect=200, **params):
        return self.request("GET", url, expect, params=params)

    def post(self, url, expect=200, **body):
        return self.request("POST", url, expect, json=body)

    def put(self, url, expect=200, **body):
        return self.request("PUT", url, expect, json=body)

    def patch(self, url, expect=200, **body):
        return self.request("PATCH", url, expect, json=body)

    def delete(self, url, expect=200, **params):
        return self.request("DELETE", url, expect, params=params)

    def keep_token(self, login_response):
        self.account = login_response
        self.headers = {"Authorization": f"Bearer {login_response['access_token']}"}
        return self


def parent_login(main, client, student_id):
    """Asks for the emailed code and types it in, as on the Gem AI portal."""
    visitor, email = Visitor(client), parent_of(student_id)
    with mock.patch.object(main, "send_otp_email") as send:
        visitor.post("/send-otp", email=email)
    (address, code), _ = send.call_args
    assert address == email
    return visitor.keep_token(visitor.post("/verify-otp", email=email, otp=str(code)))


def staff_login(client, username):
    visitor = Visitor(client)
    password = username.replace("_", "-") + "-pw"
    return visitor.keep_token(visitor.post(
        "/interview-booking/admin/login", username=username, password=password,
    ))


def student_login(client, student_id, url="/login-exam-module"):
    visitor = Visitor(client)
    return visitor.keep_token(visitor.post(
        url, student_id=student_id, password=f"{student_id}-pw",
    ))
