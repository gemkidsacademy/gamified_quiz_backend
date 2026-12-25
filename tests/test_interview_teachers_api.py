"""Interviews when students join late and when teachers change or leave.

Runs the real app against PostgreSQL, like test_center_dates_api.py. The clock
is 10:30 on Saturday 19 Dec 2026 in Sydney.
"""
from datetime import date
from unittest import mock

import pytest

from test_center_dates_api import (  # noqa: F401  (fixtures)
    client, db, main, saturday_morning,
)

CLASS_INFO = dict(center_code="SYD", class_id=1, class_year_id=1, class_day="Saturday")


@pytest.fixture
def emails(main):  # noqa: F811
    """Emails the app sends, as (to, text). None leave the test."""
    sent = []

    class Desk:
        def __init__(self, key):
            pass

        def send(self, message):
            body = message.get()
            sent.append((
                body["personalizations"][0]["to"][0]["email"], body["content"][0]["value"],
            ))
            return mock.Mock(status_code=202)

    with mock.patch.object(main, "SendGridAPIClient", Desk):
        yield sent


@pytest.fixture
def school(main, db, saturday_morning):  # noqa: F811
    """An event on 23 Dec for the Saturday selective class, held by Ann, and an
    earlier one. Ben and Cat are other teachers. Ann sees parents 10:00-11:00."""
    for name in ("Ann", "Ben", "Cat"):
        db.add(main.CenterTeacher(
            username=name, password="p", full_name=name, center_code="SYD"))
    for name in ("selective", "oc"):
        db.add(main.Class(class_name=name, center_code="SYD"))
        db.flush()
        db.add(main.ClassYearExamModule(class_name=name, year_name="Year 5", center_code="SYD"))
        db.flush()
    db.add(main.ParentTeacherInterviewEvent(
        center_code="SYD", name="Term 4", event_date=date(2026, 12, 23), location="Room 1"))
    db.add(main.ParentTeacherInterviewEvent(
        center_code="SYD", name="Term 3", event_date=date(2026, 9, 23), location="Room 1",
        status="COMPLETED"))
    db.commit()
    return db


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def allocate(client, teacher_id, event_id=1):  # noqa: F811
    return ok(client.post("/parent-teacher-interview/teacher-allocations", json={
        **CLASS_INFO, "event_id": event_id, "teacher_id": teacher_id}))["allocation_id"]


def set_hours(client, teacher_id, start="10:00", end="11:00", available=True, duration=10):  # noqa: F811
    ok(client.post("/parent-teacher-interview/teacher-availability", json=dict(
        center_code="SYD", event_id=1, teacher_id=teacher_id, is_available=available,
        start_time=start, end_time=end, slot_duration=duration, gap=0)))


def book(client, student, teacher_id, start, end):  # noqa: F811
    return client.post("/parent-teacher-interview/bookings", json=dict(
        center_code="SYD", event_id=1, teacher_id=teacher_id, student_id=student,
        parent_email=f"{student}@example.com", start_time=start, end_time=end))


def change_teacher(client, allocation_id, teacher_id, **changes):  # noqa: F811
    return client.put(f"/parent-teacher-interview/teacher-allocations/{allocation_id}", json={
        **CLASS_INFO, "event_id": 1, "teacher_id": teacher_id, **changes})


def times(client, student):  # noqa: F811
    slots = ok(client.get("/parent-teacher-interview/slots", params=dict(
        center_code="SYD", event_id=1, student_id=student)))["slots"]
    return [(slot["teacher_name"], slot["start_time"][:5]) for slot in slots]


def add_student(client, student_id, **changes):  # noqa: F811
    with mock.patch("main.send_student_credentials_email"):
        return client.post("/add_student_exam_module", json={**dict(
            id=f"9{student_id[-1]}", student_id=student_id, name=student_id, gender="F",
            student_year="Year 5", parent_email=f"{student_id}@example.com",
            class_name="selective", class_day="Saturday", center_code="SYD"), **changes})


def placed(main, db):  # noqa: F811
    db.expire_all()
    return {
        (row.event_id, row.student_id): row.allocation_id
        for row in db.query(main.ParentTeacherInterviewStudentAllocation)
    }


# ------------------------------------------------------------ late joiners


def test_a_student_who_joins_late_gets_interview_times(client, main, school):  # noqa: F811
    allocate(client, 1)
    set_hours(client, 1)
    ok(add_student(client, "late1"))
    assert times(client, "late1") == times(client, "SYD_selective")
    assert len(times(client, "late1")) == 6
    ok(book(client, "late1", 1, "10:00", "10:10"))


def test_a_late_student_goes_to_the_teacher_with_fewer_students(client, main, school):  # noqa: F811
    first = allocate(client, 1)
    second = allocate(client, 2)
    ok(add_student(client, "late1"))
    ok(add_student(client, "late2"))
    where = placed(main, school)
    assert (where[1, "SYD_selective"], where[1, "late1"], where[1, "late2"]) == (first, second, first)


def test_students_are_not_added_to_past_events_or_other_classes(client, main, school):  # noqa: F811
    allocate(client, 1, event_id=2)
    allocate(client, 1)
    ok(add_student(client, "late1"))
    ok(add_student(client, "late2", class_day="Sunday"))
    assert set(placed(main, school)) == {(2, "SYD_selective"), (1, "SYD_selective"), (1, "late1")}


def test_a_student_who_changes_class_follows_the_class(client, main, school):  # noqa: F811
    allocation = allocate(client, 1)
    edit = "/edit_student_exam_module"
    ok(client.put(edit, json=dict(gender="F", student_id="SYD_oc", class_name="selective")))
    assert placed(main, school)[1, "SYD_oc"] == allocation
    ok(client.put(edit, json=dict(gender="F", student_id="SYD_oc", is_active=False)))
    assert (1, "SYD_oc") not in placed(main, school)
    ok(client.put(edit, json=dict(gender="F", student_id="SYD_oc", is_active=True)))
    ok(client.put(edit, json=dict(gender="F", student_id="SYD_oc", class_day="Sunday")))
    assert (1, "SYD_oc") not in placed(main, school)


def test_editing_a_name_keeps_a_student_the_centre_left_out(client, main, school):  # noqa: F811
    allocation = allocate(client, 1)
    ok(client.put(
        f"/parent-teacher-interview/teacher-allocations/{allocation}/students",
        params={"center_code": "SYD"}, json={"student_ids": []}))
    ok(client.put("/edit_student_exam_module", json=dict(gender="F", student_id="SYD_selective", name="New")))
    assert placed(main, school) == {}


def test_a_student_with_a_booking_keeps_it_when_changing_class(client, main, school):  # noqa: F811
    allocation = allocate(client, 1)
    set_hours(client, 1)
    ok(book(client, "SYD_selective", 1, "10:00", "10:10"))
    ok(client.put("/edit_student_exam_module", json=dict(gender="F", 
        student_id="SYD_selective", class_day="Sunday")))
    assert placed(main, school) == {(1, "SYD_selective"): allocation}


# -------------------------------------------------------- replaced teachers


@pytest.fixture
def booked(client, school):  # noqa: F811
    """Two parents have booked Ann, at 10:00 and at 10:20."""
    allocation = allocate(client, 1)
    set_hours(client, 1)
    ok(add_student(client, "late1"))
    ok(book(client, "SYD_selective", 1, "10:00", "10:10"))
    ok(book(client, "late1", 1, "10:20", "10:30"))
    return allocation


def bookings(client):  # noqa: F811
    rows = ok(client.get("/parent-teacher-interview/bookings", params={"center_code": "SYD"}))
    return [
        (row["teacher_name"], row["start_time"][:5], row["student_id"])
        for row in rows["bookings"] if row["booking_status"] == "BOOKED"
    ]


def test_bookings_move_to_the_new_teacher_at_the_same_times(client, booked, emails):  # noqa: F811
    message = ok(change_teacher(client, booked, 2))["message"]
    assert "moved to the new teacher: 2. Parents emailed: 2." in message
    assert bookings(client) == [("Ben", "10:00", "SYD_selective"), ("Ben", "10:20", "late1")]
    assert sorted(to for to, _ in emails) == ["SYD_selective@example.com", "late1@example.com"]
    assert all("Ben" in text and "23 December 2026" in text for _, text in emails)
    # Ben had no hours set, so he takes over Ann's and parents can still move.
    assert times(client, "late1")[0] == ("Ben", "10:10")
    ok(client.put("/parent-teacher-interview/bookings/2", json=dict(
        center_code="SYD", start_time="10:50", end_time="11:00")))


def test_interviews_held_earlier_today_stay_with_their_teacher(client, main, booked, school, emails):  # noqa: F811
    # It is 10:30 on the event day: one interview is over, the other moved to 10:50.
    ok(client.put("/parent-teacher-interview/bookings/2", json=dict(
        center_code="SYD", start_time="10:50", end_time="11:00")))
    school.query(main.ParentTeacherInterviewEvent).filter_by(id=1).update(
        {"event_date": date(2026, 12, 19)})
    school.commit()
    ok(change_teacher(client, booked, 2))
    assert bookings(client) == [("Ann", "10:00", "SYD_selective"), ("Ben", "10:50", "late1")]
    assert len(emails) == 1


def test_a_teacher_who_cannot_take_the_times_is_refused(client, booked, emails):  # noqa: F811
    set_hours(client, 2, start="10:10")
    refused = change_teacher(client, booked, 2)
    assert refused.status_code == 409 and "10:00." in refused.json()["detail"]
    set_hours(client, 3, available=False)
    refused = change_teacher(client, booked, 3)
    assert refused.status_code == 409 and "not available" in refused.json()["detail"]
    assert {row[0] for row in bookings(client)} == {"Ann"} and emails == []


def test_a_clash_with_the_new_teachers_own_interviews_is_refused(client, main, school, booked, emails):  # noqa: F811
    # Ben's own interview, 10:05 to 10:20, overlaps the one at 10:00.
    ok(client.post("/parent-teacher-interview/teacher-allocations", json={
        **CLASS_INFO, "class_id": 2, "class_year_id": 2, "event_id": 1, "teacher_id": 2}))
    set_hours(client, 2, start="10:05", end="11:05", duration=15)
    ok(book(client, "SYD_oc", 2, "10:05", "10:20"))
    set_hours(client, 2, start="10:00", end="11:00")
    refused = change_teacher(client, booked, 2)
    assert refused.status_code == 409 and "at 10:00." in refused.json()["detail"]
    # Times that overlap a booking of another length are not offered either.
    assert [start for _, start in times(client, "SYD_oc")] == ["10:20", "10:30", "10:40", "10:50"]


def test_a_failed_email_is_reported_and_the_change_stays(client, main, booked):  # noqa: F811
    with mock.patch.object(main, "SendGridAPIClient", side_effect=OSError):
        message = ok(change_teacher(client, booked, 2))["message"]
    assert "Parents emailed: 0. Please contact the other parents." in message
    assert bookings(client)[0][0] == "Ben"


def test_the_class_cannot_change_once_parents_have_booked(client, booked, emails):  # noqa: F811
    refused = change_teacher(client, booked, 1, class_id=2, class_year_id=2)
    assert refused.status_code == 409 and "already booked" in refused.json()["detail"]


def test_changing_the_class_brings_the_new_classs_students(client, main, school, emails):  # noqa: F811
    allocation = allocate(client, 1)
    ok(change_teacher(client, allocation, 1, class_id=2, class_year_id=2))
    assert placed(main, school) == {(1, "SYD_oc"): allocation}


def test_a_student_given_to_another_teacher_brings_the_booking(client, main, booked, emails):  # noqa: F811
    second = allocate(client, 2)

    def tick(allocation, students):
        return ok(client.put(
            f"/parent-teacher-interview/teacher-allocations/{allocation}/students",
            params={"center_code": "SYD"}, json={"student_ids": students}))

    tick(booked, ["SYD_selective"])
    assert "moved to the new teacher: 1" in tick(second, ["late1"])["message"]
    assert bookings(client) == [("Ann", "10:00", "SYD_selective"), ("Ben", "10:20", "late1")]
    assert len(emails) == 1


# --------------------------------------------------------- deleted teachers


def delete_teacher(main, client, teacher_id):  # noqa: F811
    main.app.dependency_overrides[main.require_super_admin] = lambda: None
    try:
        return client.delete(f"/delete-center-teacher/{teacher_id}")
    finally:
        main.app.dependency_overrides.clear()


def test_a_teacher_with_upcoming_interviews_is_not_deleted(client, main, booked, emails):  # noqa: F811
    refused = delete_teacher(main, client, 1)
    assert refused.status_code == 409 and "Term 4 on 23 December 2026" in refused.json()["detail"]
    ok(change_teacher(client, booked, 2))
    ok(delete_teacher(main, client, 1))


def test_past_bookings_stay_when_the_teacher_is_deleted(client, main, booked, school, emails):  # noqa: F811
    school.query(main.ParentTeacherInterviewEvent).filter_by(id=1).update(
        {"event_date": date(2026, 12, 18)})
    school.commit()
    ok(delete_teacher(main, client, 1))
    assert [row[0] for row in bookings(client)] == ["Ann", "Ann"]

    def history():
        return [row["teacher"] for row in ok(client.get(
            "/parent-teacher-interview/completed-events/1/bookings",
            params={"center_code": "SYD"}))["bookings"]]

    assert history() == ["Ann", "Ann"]
    login = client.post("/login-exam-module", json={"student_id": "Ann", "password": "p"})
    assert login.status_code != 200
    # Teachers deleted before names were kept.
    school.query(main.DeletedCenterTeacher).delete()
    school.commit()
    assert history() == ["Former teacher", "Former teacher"]


# ------------------------------------------------------------- reminders


def test_saved_reminder_settings_do_not_break_the_reminders(client, main, booked, school, emails):  # noqa: F811
    from test_center_dates_api import SATURDAY_MORNING

    ok(client.put("/parent-teacher-interview/reminder-settings", json=dict(
        center_code="SYD", event_id=1, one_day_before_enabled=True,
        thirty_minutes_before_enabled=False)))
    main.parent_teacher_interview_reminder_scheduler_job(
        "SYD", SATURDAY_MORNING.astimezone(main.center_zone(school, "SYD")), school)
    assert emails == []
