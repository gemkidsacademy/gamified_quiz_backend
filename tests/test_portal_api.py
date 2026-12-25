"""Interview bookings, homework support and notifications on the Gem AI portal.

Runs the real app against PostgreSQL (see conftest.py), with staff setting
things up and parents booking through the same requests that the website
makes. The clock is fixed at world.NOW. Every test runs with the login check
both logging and blocking, so blocking can't break a booking unnoticed.
"""
from datetime import date, timedelta
from unittest import mock

import pytest

import portal_world as world
from portal_world import AMY, BEN, MIA, Visitor, gap_here, known_gap, parent_of

INTERVIEWS = "/parent-teacher-interview"
HOMEWORK = "/homework-support"


@pytest.fixture(autouse=True)
def clock(main):
    with world.clock_at(main, world.NOW):
        yield


@pytest.fixture
def admin(people, client, mode):
    return world.staff_login(client, "SYD_admin")


@pytest.fixture
def parents(main, people, client, mode):
    return {who: world.parent_login(main, client, who) for who in (AMY, BEN, MIA)}


def tokenless_requests(client):
    return Visitor(client).get("/auth/audit")["tokenless_requests"]


# ---------------------------------------------------------------- interviews


def set_up_interviews(client, code="SYD", day="2027-02-20"):
    """An admin adds an event, gives the class to the teacher and sets the
    teacher's hours: 9:00 to 10:00, 15 minutes each with a 5 minute gap."""
    admin = world.staff_login(client, f"{code}_admin")
    event_id = admin.post(
        f"{INTERVIEWS}/events", center_code=code, name="Term 1", event_date=day,
        location="Room 1",
    )["event_id"]
    [teacher] = admin.get(f"{INTERVIEWS}/teachers", center_code=code)["teachers"]
    [class_] = admin.get(f"{INTERVIEWS}/classes", center_code=code)["classes"]
    [year] = admin.get(
        f"{INTERVIEWS}/class-years", center_code=code, class_name=class_["class_name"],
    )["class_years"]
    admin.post(
        f"{INTERVIEWS}/teacher-allocations", center_code=code, event_id=event_id,
        teacher_id=teacher["id"], class_id=class_["id"], class_year_id=year["id"],
        class_day="Saturday",
    )
    admin.post(
        f"{INTERVIEWS}/teacher-availability", center_code=code, event_id=event_id,
        teacher_id=teacher["id"], is_available=True, start_time="09:00",
        end_time="10:00", slot_duration=15, gap=5,
    )
    return event_id, teacher["id"]


def free_times(visitor, event_id, student_id):
    slots = visitor.get(
        f"{INTERVIEWS}/slots", center_code=student_id[:3], event_id=event_id,
        student_id=student_id,
    )["slots"]
    return [slot["start_time"][:5] for slot in slots]


def interview_request(event, student_id, start, end):
    event_id, teacher_id = event
    return dict(
        center_code=student_id[:3], event_id=event_id, teacher_id=teacher_id,
        student_id=student_id, parent_email=parent_of(student_id),
        start_time=start, end_time=end,
    )


def book(parent, event, student_id, start="09:00", end="09:15", expect=200):
    return parent.post(
        f"{INTERVIEWS}/bookings", expect, **interview_request(event, student_id, start, end),
    )


def test_parents_book_an_interview_and_staff_see_it(admin, parents, client):
    event = event_id, teacher_id = set_up_interviews(client)
    assert free_times(parents[AMY], event_id, AMY) == ["09:00", "09:20", "09:40"]

    booking = book(parents[AMY], event, AMY)
    assert booking["booking_status"] == "BOOKED"
    assert free_times(parents[BEN], event_id, BEN) == ["09:20", "09:40"]

    teacher = world.staff_login(client, "SYD_teacher")
    assert teacher.account["interview_admin"]["teacher_id"] == teacher_id
    for staff, filters in ((admin, {}), (teacher, {"teacher_id": teacher_id})):
        [row] = staff.get(f"{INTERVIEWS}/bookings", center_code="SYD", **filters)["bookings"]
        assert (row["student_id"], row["teacher_name"]) == (AMY, "SYD Teacher")
        assert (row["event_date"], row["start_time"]) == ("2027-02-20", "09:00:00")
    assert admin.get(
        f"{INTERVIEWS}/bookings", center_code="SYD", teacher_id=teacher_id + 1000,
    )["bookings"] == []
    assert tokenless_requests(client) == []


def test_an_interview_time_is_only_given_to_one_family(admin, parents, client):
    event = set_up_interviews(client)
    book(parents[AMY], event, AMY)
    assert "already been booked" in book(parents[BEN], event, BEN, expect=400)["detail"]
    again = book(parents[AMY], event, AMY, "09:20", "09:35", expect=400)
    assert "already has an interview booking" in again["detail"]


def test_changing_an_interview_frees_the_old_time(admin, parents, client):
    event = event_id, _ = set_up_interviews(client)
    booking_id = book(parents[AMY], event, AMY)["booking_id"]
    book(parents[BEN], event, BEN, "09:20", "09:35")

    url = f"{INTERVIEWS}/bookings/{booking_id}"
    taken = parents[AMY].put(
        url, 400, center_code="SYD", start_time="09:20", end_time="09:35",
    )
    assert "already been booked" in taken["detail"]
    parents[AMY].put(url, center_code="SYD", start_time="09:40", end_time="09:55")
    assert free_times(parents[AMY], event_id, AMY) == ["09:00"]

    booked = [
        (row["student_id"], row["start_time"][:5])
        for row in admin.get(f"{INTERVIEWS}/bookings", center_code="SYD")["bookings"]
        if row["booking_status"] == "BOOKED"
    ]
    assert sorted(booked) == [(AMY, "09:40"), (BEN, "09:20")]


@pytest.mark.parametrize("start,end,reason", [
    ("08:40", "08:55", "outside the teacher's availability"),
    ("09:50", "10:05", "outside the teacher's availability"),
    ("09:00", "09:30", "slot duration"),
    ("09:15", "09:00", "later than start"),
])
def test_a_time_the_teacher_does_not_offer_is_refused(
    admin, parents, client, start, end, reason,
):
    event = set_up_interviews(client)
    assert reason in book(parents[AMY], event, AMY, start, end, expect=400)["detail"]


def test_no_times_when_the_teacher_is_away(admin, parents, client):
    event = event_id, teacher_id = set_up_interviews(client)
    admin.post(
        f"{INTERVIEWS}/teacher-availability", center_code="SYD", event_id=event_id,
        teacher_id=teacher_id, is_available=False,
    )
    assert free_times(parents[AMY], event_id, AMY) == []
    assert "not currently available" in book(parents[AMY], event, AMY, expect=400)["detail"]


def test_an_interview_cannot_be_booked_or_changed_once_it_has_started(
    main, admin, parents, client,
):
    event = set_up_interviews(client)
    booking_id = book(parents[AMY], event, AMY)["booking_id"]
    # 9:05 on the day, in Sydney.
    with world.clock_at(main, world.NOW + timedelta(days=10, minutes=-55)):
        change = parents[AMY].put(
            f"{INTERVIEWS}/bookings/{booking_id}", 400, center_code="SYD",
            start_time="09:40", end_time="09:55",
        )
        assert "already taken place" in change["detail"]
        late = book(parents[BEN], event, BEN, expect=400)
        assert "already passed" in late["detail"]
        book(parents[BEN], event, BEN, "09:20", "09:35")


def test_an_event_with_bookings_cannot_be_deleted(admin, parents, client):
    event = event_id, _ = set_up_interviews(client)
    booking_free, _ = set_up_interviews_again(admin)
    book(parents[AMY], event, AMY)
    url = f"{INTERVIEWS}/events"
    assert "bookings already exist" in admin.delete(
        f"{url}/{event_id}", 400, center_code="SYD")["detail"]
    admin.delete(f"{url}/{booking_free}", center_code="SYD")
    assert [e["id"] for e in admin.get(url, center_code="SYD")["events"]] == [event_id]


def set_up_interviews_again(admin):
    event = admin.post(
        f"{INTERVIEWS}/events", center_code="SYD", name="Term 2",
        event_date="2027-05-01", location="Room 1",
    )
    return event["event_id"], None


def test_an_invitation_is_emailed_once_and_opens_the_right_event(
    main, admin, parents, client,
):
    event_id, _ = set_up_interviews(client)
    where = dict(center_code="SYD", student_id=AMY)
    parents[AMY].get(f"{INTERVIEWS}/my-event", 404, **where)

    with mock.patch.object(main, "SendGridAPIClient") as mail:
        for expected in ("SENT", "ALREADY_SENT"):
            answer = admin.post(
                f"{INTERVIEWS}/send-invitations", center_code="SYD",
                event_id=event_id, student_ids=[AMY],
            )
            assert answer["results"][0]["status"] == expected
    [sent] = mail.return_value.send.call_args_list
    message = str(sent.args[0].get())
    assert parent_of(AMY) in message
    assert f"event_id={event_id}&student_id={AMY}" in message

    assert parents[AMY].get(f"{INTERVIEWS}/my-event", **where) == {"event_id": event_id}
    invited = {
        row["student_id"]: row["status"]
        for row in admin.get(
            f"{INTERVIEWS}/invitations", center_code="SYD", event_id=event_id,
        )["invitations"]
    }
    assert invited == {AMY: "SENT", BEN: "NOT_SENT"}


def test_interviews_of_two_centres_stay_apart(admin, parents, client, mode):
    sydney = set_up_interviews(client)
    melbourne = set_up_interviews(client, "MEL")
    book(parents[AMY], sydney, AMY)
    book(parents[MIA], melbourne, MIA)
    for code, student in (("SYD", AMY), ("MEL", MIA)):
        rows = world.staff_login(client, f"{code}_admin").get(
            f"{INTERVIEWS}/bookings", center_code=code)["bookings"]
        assert [row["student_id"] for row in rows] == [student]
    # A Melbourne student can't be booked into the Sydney event. Once blocking
    # is on, a parent can't name another centre at all.
    wrong = interview_request(sydney, MIA, "09:20", "09:35")
    parents[MIA].post(f"{INTERVIEWS}/bookings", 404, **wrong)
    parents[MIA].post(
        f"{INTERVIEWS}/bookings", 403 if mode == "enforce" else 404,
        **{**wrong, "center_code": "SYD"})


def test_a_parent_only_receives_their_own_booking(admin, parents, client):
    event = set_up_interviews(client)
    book(parents[AMY], event, AMY)
    book(parents[BEN], event, BEN, "09:20", "09:35")
    rows = parents[AMY].get(f"{INTERVIEWS}/bookings", center_code="SYD")["bookings"]
    assert [row["student_id"] for row in rows] == [AMY]
    assert parent_of(BEN) not in str(rows)


def test_a_parent_cannot_move_another_familys_interview(admin, parents, client, mode):
    event = set_up_interviews(client)
    booking_id = book(parents[BEN], event, BEN)["booking_id"]
    parents[AMY].put(
        f"{INTERVIEWS}/bookings/{booking_id}", 403 if mode == "enforce" else 200,
        center_code="SYD", start_time="09:20", end_time="09:35",
    )


# ---------------------------------------------------------- homework support


def set_up_homework(client, main, people, code="SYD", capacity=1, class_day="Saturday"):
    """Term from Monday 1 February. Homework support in weeks 1 and 2, at
    9:00 and 10:00, with bookings closing on Fridays at 17:00."""
    term = main.AcademicTerm(
        center_code=code, term_name="Term 1", start_date=date(2027, 2, 1),
        end_date=date(2027, 4, 11), number_of_weeks=10, is_active=True,
    )
    people.add(term)
    people.add(main.SchedulerConfiguration(
        center_code=code, scheduler_enabled=False, run_time=main.datetime_time(18, 0),
        timezone="Australia/Sydney",
    ))
    people.commit()
    admin = world.staff_login(client, f"{code}_admin")
    admin.put(
        f"/homework/configuration/by-center/{code}", term_id=term.id, class_day=class_day,
        selected_weeks=[{"week_number": 1}, {"week_number": 2}],
        time_slots=[
            {"week_number": week, "start_time": start, "end_time": end, "capacity": capacity}
            for week in (1, 2) for start, end in (("09:00", "10:00"), ("10:00", "11:00"))
        ],
        booking_cutoff={"day": "Friday", "time": "17:00"},
    )
    return admin


def homework_slots(parent, student_id):
    return parent.post(
        f"{HOMEWORK}/parent/time-slots", parent_email=parent_of(student_id),
    )["time_slots"]


def answer(parent, student_id, slot_id=None, expect=200):
    return parent.post(
        f"{HOMEWORK}/parent/response", expect, parent_email=parent_of(student_id),
        response="ATTENDING" if slot_id else "NOT_ATTENDING", selected_time_slot_id=slot_id,
    )


def homework_page(parent, student_id):
    return parent.post(
        f"{HOMEWORK}/parent/dashboard", parent_email=parent_of(student_id),
    )


def test_parents_answer_and_staff_see_who_is_coming(main, people, parents, client):
    admin = set_up_homework(client, main, people)
    page = homework_page(parents[AMY], AMY)
    assert (page["week_number"], page["session_date"]) == (2, "Saturday, February 13, 2027")
    assert (page["booking_status"], page["bookings_closed"]) == ("NOT_BOOKED", False)

    nine, ten = homework_slots(parents[AMY], AMY)
    assert (nine["start_time"], nine["available_places"]) == ("09:00 AM", 1)
    answer(parents[AMY], AMY, nine["id"])
    answer(parents[BEN], BEN)

    page = homework_page(parents[AMY], AMY)
    assert (page["booking_status"], page["booking_start_time"]) == ("BOOKED", "09:00:00")
    assert [s["available_places"] for s in homework_slots(parents[BEN], BEN)] == [0, 1]

    report = admin.get(f"{HOMEWORK}/admin/responses", center_code="SYD")
    assert report["summary"] == {
        "total_students": 2, "attending": 1, "not_attending": 1, "no_response": 0,
    }
    assert {s["student_id"]: (s["response"], s["time_slot"]) for s in report["students"]} == {
        AMY: ("ATTENDING", "09:00 AM - 10:00 AM"), BEN: ("NOT_ATTENDING", None),
    }
    assert tokenless_requests(client) == []


def test_changing_a_homework_answer_replaces_it(main, people, parents, client):
    set_up_homework(client, main, people)
    nine, ten = homework_slots(parents[AMY], AMY)
    answer(parents[AMY], AMY, nine["id"])
    answer(parents[AMY], AMY, ten["id"])
    assert [s["booked"] for s in homework_slots(parents[AMY], AMY)] == [0, 1]
    answer(parents[AMY], AMY)
    assert [s["booked"] for s in homework_slots(parents[AMY], AMY)] == [0, 0]
    assert homework_page(parents[AMY], AMY)["response"] == "NOT_ATTENDING"


def test_a_parent_cannot_change_to_a_full_homework_time(main, people, parents, client):
    set_up_homework(client, main, people)
    nine, ten = homework_slots(parents[AMY], AMY)
    answer(parents[AMY], AMY, nine["id"])
    answer(parents[BEN], BEN, ten["id"])
    answer(parents[BEN], BEN, nine["id"], expect=409)


def test_a_parent_cannot_book_a_full_homework_time(main, people, parents, client):
    set_up_homework(client, main, people)
    nine, _ = homework_slots(parents[AMY], AMY)
    answer(parents[AMY], AMY, nine["id"])
    answer(parents[BEN], BEN, nine["id"], expect=409)
    answer(parents[AMY], AMY, nine["id"])  # keeps the place she has


@pytest.mark.parametrize("hours_from_now,closed", [(54, False), (55, True)])
def test_homework_bookings_close_on_friday_at_5pm(
    main, people, parents, client, hours_from_now, closed,
):
    set_up_homework(client, main, people)
    nine, _ = homework_slots(parents[AMY], AMY)
    with world.clock_at(main, world.NOW + timedelta(hours=hours_from_now)):
        assert homework_page(parents[AMY], AMY)["bookings_closed"] is closed
        answer(parents[AMY], AMY, nine["id"], expect=403 if closed else 200)


def test_homework_times_of_another_week_or_centre_are_refused(
    main, people, parents, client,
):
    set_up_homework(client, main, people)
    set_up_homework(client, main, people, "MEL")
    with world.clock_at(main, world.NOW - timedelta(weeks=1)):
        last_week = homework_slots(parents[AMY], AMY)[0]["id"]
    melbourne = homework_slots(parents[MIA], MIA)[0]["id"]
    for slot_id in (last_week, melbourne, 99999):
        answer(parents[AMY], AMY, slot_id, expect=400)


def test_the_homework_date_follows_the_centres_class_day(main, people, parents, client):
    set_up_homework(client, main, people, class_day="Sunday")
    nine, _ = homework_slots(parents[AMY], AMY)
    answer(parents[AMY], AMY, nine["id"])
    assert homework_page(parents[AMY], AMY)["session_date"] == "Sunday, February 14, 2027"
    page = parents[AMY].post(
        f"{HOMEWORK}/parent/invitation", parent_email=parent_of(AMY))
    assert page["session_date"] == "Sunday, February 14, 2027"


@known_gap("the portal opens only one child for each parent email")
def test_a_parent_with_two_children_can_answer_for_both(main, people, parents, client):
    people.query(main.Student).filter_by(student_id=BEN).update(
        {"parent_email": parent_of(AMY)})
    people.commit()
    admin = set_up_homework(client, main, people, capacity=5)
    nine, _ = homework_slots(parents[AMY], AMY)
    answer(parents[AMY], AMY, nine["id"])
    report = admin.get(f"{HOMEWORK}/admin/responses", center_code="SYD")
    with gap_here():
        assert report["summary"]["no_response"] == 0


# ------------------------------------------------------------- notifications


def notification(**changes):
    return {
        "center_code": "SYD", "title": "Holiday hours", "text": "Closed on Monday",
        "image": None, "displayMode": "text", "startDate": "2027-02-10",
        "endDate": "2027-02-12", "active": True, **changes,
    }


def test_a_notification_reaches_the_parents_of_its_centre_only(admin, parents, client):
    saved = admin.post("/notifications", **notification())["notification"]
    [shown] = parents[AMY].get("/notifications", center_code="SYD")["notifications"]
    assert shown == saved
    assert (shown["title"], shown["active"]) == ("Holiday hours", True)
    assert parents[MIA].get("/notifications", center_code="MEL")["notifications"] == []
    assert tokenless_requests(client) == []


def test_a_notification_can_be_changed_and_switched_off(admin, parents, client, mode):
    saved = admin.post("/notifications", **notification())["notification"]
    url = f"/notifications/{saved['id']}"
    admin.put(url, **notification(title="New hours"))
    assert admin.patch(f"{url}/active", center_code="SYD")["active"] is False
    [shown] = parents[AMY].get("/notifications", center_code="SYD")["notifications"]
    assert (shown["title"], shown["active"]) == ("New hours", False)

    melbourne = world.staff_login(client, "MEL_admin")
    refused = 403 if mode == "enforce" else 404
    melbourne.put(url, refused, **notification(center_code="MEL"))
    melbourne.patch(f"{url}/active", refused, center_code="MEL")


@pytest.mark.parametrize("changes", [
    {"endDate": "2027-02-09"}, {"title": ""}, {"text": ""},
    {"displayMode": "image"}, {"displayMode": "video"},
])
def test_an_incomplete_notification_is_refused(admin, client, changes):
    admin.post("/notifications", 400, **notification(**changes))
    assert admin.get("/notifications", center_code="SYD")["notifications"] == []


# ---------------------------------------------------------- clearing bookings


@pytest.fixture
def boss(main, people, client, mode):
    people.add(main.AdminUser(
        username="boss", password="boss-pw", full_name="Boss", role="SUPER_ADMIN",
    ))
    people.commit()
    return world.staff_login(client, "boss")


@pytest.fixture
def booked(client, main, people, parents, boss):
    """Amy (Sydney) and Mia (Melbourne) each have an interview and a homework
    place. Amy's interview was moved once and she has had a reminder."""
    events = {AMY: set_up_interviews(client), MIA: set_up_interviews(client, "MEL")}
    for who, event in events.items():
        booking_id = book(parents[who], event, who)["booking_id"]
        parents[who].put(
            f"{INTERVIEWS}/bookings/{booking_id}", center_code=who[:3],
            start_time="09:20", end_time="09:35",
        )
        people.add(main.ParentTeacherInterviewReminderLog(
            center_code=who[:3], booking_id=booking_id, reminder_type="24_HOURS"))
        people.add(main.PTIReminderDiagnosticLog(
            center_code=who[:3], booking_id=booking_id, reminder_type="24_HOURS",
            execution_id="x", scheduler_pid=1, triggered_at=main.datetime(2027, 2, 9),
            status="SENT"))
        people.commit()
        set_up_homework(client, main, people, who[:3])
        answer(parents[who], who, homework_slots(parents[who], who)[0]["id"])
    return events


def rows_left(main, people, code):
    people.expire_all()
    return {
        kind: [people.query(model).filter_by(center_code=code).count() for model in models]
        for kind, models in main.CLEARABLE.items()
    }


def test_the_main_admin_clears_one_centres_bookings(main, people, parents, boss, booked):
    before = rows_left(main, people, "SYD")
    melbourne = rows_left(main, people, "MEL")
    assert (before["interviews"], before["homework"]) == ([1, 2, 1, 1], [1])
    assert boss.get("/bookings/count", center_code="SYD") == {
        "events": 1, "hours": 1, "interviews": 1, "homework": 1}

    assert boss.post("/bookings/clear", center_code="SYD", interviews=True, homework=True) == {
        "interviews": 1, "homework": 1}
    assert rows_left(main, people, "SYD") == {
        **before, "interviews": [0, 0, 0, 0], "homework": [0]}
    assert rows_left(main, people, "MEL") == melbourne

    # The event, the hours and the homework weeks are still there to book.
    assert free_times(parents[AMY], booked[AMY][0], AMY) == ["09:00", "09:20", "09:40"]
    book(parents[AMY], booked[AMY], AMY)
    nine, _ = homework_slots(parents[AMY], AMY)
    assert nine["available_places"] == 1
    answer(parents[AMY], AMY, nine["id"])


@pytest.mark.parametrize("chosen,gone", [
    ("events", {"events", "hours", "interviews"}),
    ("hours", {"hours", "interviews"}),
    ("interviews", {"interviews"}),
    ("homework", {"homework"}),
])
def test_only_the_chosen_kind_is_cleared_with_what_needs_it(
    main, people, boss, booked, chosen, gone,
):
    before = rows_left(main, people, "SYD")
    melbourne = rows_left(main, people, "MEL")
    assert boss.post("/bookings/clear", center_code="SYD", **{chosen: True}) == dict.fromkeys(gone, 1)
    assert rows_left(main, people, "SYD") == {
        kind: [0] * len(rows) if kind in gone else rows for kind, rows in before.items()}
    assert rows_left(main, people, "MEL") == melbourne


def test_interviews_can_be_set_up_again_after_clearing(main, people, client, parents, boss, booked):
    boss.post("/bookings/clear", center_code="SYD", events=True)
    assert boss.get(f"{INTERVIEWS}/events", center_code="SYD")["events"] == []
    event = set_up_interviews(client)
    book(parents[AMY], event, AMY)
    assert people.query(main.Student).filter_by(student_id=AMY).count() == 1


def test_clearing_needs_a_choice_and_a_centre(main, people, boss, booked):
    boss.post("/bookings/clear", 400, center_code="SYD")
    boss.post("/bookings/clear", 404, center_code="NONE", homework=True)
    assert rows_left(main, people, "SYD")["homework"] == [1]


def test_only_the_main_admin_clears_bookings(main, people, client, admin, parents, booked):
    before = rows_left(main, people, "SYD")
    visitors = (
        (admin, 403), (world.staff_login(client, "SYD_teacher"), 401), (parents[AMY], None),
        (Visitor(client), 401),
    )
    for visitor, status in visitors:
        # The login check refuses a parent first when it is blocking.
        for method, url, extra in (
            ("GET", "/bookings/count?center_code=SYD", {}),
            ("POST", "/bookings/clear", {"json": {"center_code": "SYD", "interviews": True}}),
        ):
            response = client.request(method, url, headers=visitor.headers, **extra)
            assert response.status_code in ((status,) if status else (401, 403)), url
    assert rows_left(main, people, "SYD") == before
