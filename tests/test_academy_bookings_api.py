"""Uploading the Academy Bookings export against the real app and PostgreSQL."""
import json

import pytest

from test_center_dates_api import client, db, main, saturday_morning  # noqa: F401  (fixtures)
from test_early_quizzes_api import term  # noqa: F401  (OC Monday, Selective Saturday)
from test_academy_bookings import booking, excel

SELECTIVE = "Year 5 Selective Tuesday 5:00 PM-8:00 PM"
SATURDAY = "Selective - Year 5 - Saturday - 9:00am to 12:00pm"
SATURDAY_2 = "Selective - Year 5 - Saturday - 1:00pm to 4:00pm"
UNCLEAR = "Year 6-Friday 3:30 pm-6:00 pm"
YEAR_12 = "Year 12 Maths Standard 2: Thursday 6:00 pm-8:00 pm"
HOMEWORK = "Homework - Saturday - 2:00 PM to 4:00 PM"


@pytest.fixture(autouse=True)
def centre(main, db, term, saturday_morning, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-please-change-0123456789abcdef")
    for name in ("oc", "selective"):
        db.add(main.Class(center_code="SYD", class_name=name))
    for name, role, code in (("syd", "CENTER_ADMIN", "SYD"), ("mel", "CENTER_ADMIN", "MEL"),
                             ("boss", "SUPER_ADMIN", None)):
        db.add(main.AdminUser(username=name, password="x", full_name=name, role=role, center_code=code))
    db.commit()


@pytest.fixture
def send(main, client, term):  # noqa: F811
    def post(step, contents, classes=None, who=("admin", "syd")):
        data = {"center_code": "SYD", "term_id": term.id}
        if classes is not None:
            data["classes"] = json.dumps(classes)
        headers = {"Authorization": f"Bearer {main.issue_token(*who, 'x')}"} if who else {}
        return client.post(f"/academy-bookings/{step}", data=data, headers=headers,
                           files={"file": ("enrolments.xlsx", contents)})
    return post


@pytest.fixture
def upload(send):
    """Reviews and saves a file, with changes to the suggested classes."""
    def run(contents, **changes):
        classes = send("preview", contents).json()["classes"]
        for item in classes:
            item.update(changes.get("change", {}).get(item["name"], {}))
        response = send("save", contents, classes)
        assert response.status_code == 200, response.text
        return response.json()
    return run


def roster(main, db):  # noqa: F811
    db.expire_all()
    rows = db.query(main.ClassEnrolment, main.TeachingClass.source_name).join(
        main.TeachingClass, main.TeachingClass.id == main.ClassEnrolment.class_id)
    return {(name, row.student_name): row for row, name in rows}


def class_list(main, db):  # noqa: F811
    db.expire_all()
    return {(c.category, c.class_year, c.class_day) for c in db.query(main.ClassConfiguration)}


def test_the_preview_reads_the_classes_and_saves_nothing(send, main, db):  # noqa: F811
    before = class_list(main, db)
    body = send("preview", excel(
        booking(SELECTIVE, "Amy"), booking(UNCLEAR, "Ben", grade="Year 6"), booking(HOMEWORK, "Amy"),
    )).json()
    found = {item["name"]: item for item in body["classes"]}
    assert found[SELECTIVE] == {
        "name": SELECTIVE, "weekly": True, "program": "selective", "years": ["Year 5"],
        "days": ["Tuesday"], "skip_reason": "", "time": "17:00 to 20:00", "students": 1,
        "grades": ["Year 5"], "checked_before": False,
    }
    assert found[UNCLEAR]["weekly"] and found[UNCLEAR]["program"] == ""
    assert not found[HOMEWORK]["weekly"]
    assert body["programs"] == ["oc", "selective"]
    assert not roster(main, db) and class_list(main, db) == before
    assert not db.query(main.TeachingClass).count()


def test_saving_makes_the_class_lists(upload, main, db):  # noqa: F811
    db.query(main.Student).filter_by(student_id="SYD_oc").update(
        {"name": "Amy Lee", "parent_email": "P@example.com"})
    db.commit()
    result = upload(excel(
        booking(SELECTIVE, "Amy Lee"), booking(SATURDAY, "Ben"), booking(SATURDAY_2, "Cam"),
        booking(HOMEWORK, "Dee"),
    ))
    assert result == {
        "classes": 3, "students": 3, "joined": 3, "left": 0, "without_login": 2,
        # Amy's login still has last term's class, and the chatbot follows it.
        "logins_that_differ": [{"name": "Amy Lee", "login": "oc Year 5 Monday", "class": SELECTIVE}],
        "added_to_class_list": ["selective Year 5 Tuesday"],
    }
    rows = roster(main, db)
    # Two classes for the same year and day stay apart, and homework
    # support students are not kept.
    assert set(rows) == {(SELECTIVE, "Amy Lee"), (SATURDAY, "Ben"), (SATURDAY_2, "Cam")}
    assert rows[SELECTIVE, "Amy Lee"].student_id == "SYD_oc"
    assert str(rows[SELECTIVE, "Amy Lee"].started_on) == "2026-12-19"  # the centre's day
    assert class_list(main, db) == {
        ("oc", "Year 5", "Monday"), ("selective", "Year 5", "Saturday"), ("selective", "Year 5", "Tuesday"),
    }


def test_the_next_upload_updates_who_is_in_the_class(upload, main, db):  # noqa: F811
    upload(excel(booking(SELECTIVE, "Amy"), booking(SELECTIVE, "Ben")))
    result = upload(excel(
        booking(SELECTIVE, "Amy"), booking(SELECTIVE, "Ben", status="Cancelled"), booking(SELECTIVE, "Cam"),
    ))
    assert (result["joined"], result["left"], result["added_to_class_list"]) == (1, 1, [])
    rows = roster(main, db)
    assert {name for (_, name), row in rows.items() if row.ended_on is None} == {"Amy", "Cam"}
    assert str(rows[SELECTIVE, "Ben"].ended_on) == "2026-12-19"


def test_a_login_is_right_if_it_names_one_of_the_classes(upload, main, db):  # noqa: F811
    db.query(main.Student).filter_by(student_id="SYD_oc").update({
        "name": "Amy", "parent_email": "p@example.com", "class_name": "OC, Selective", "class_day": "Saturday"})
    db.commit()
    assert upload(excel(booking(SELECTIVE, "Amy"), booking(SATURDAY, "Amy")))["logins_that_differ"] == []


def test_a_class_without_a_program_has_a_list_but_no_quizzes(send, upload, main, db):  # noqa: F811
    before = class_list(main, db)
    contents = excel(booking(YEAR_12, "Ben", grade="Year 12"))
    assert send("preview", contents).json()["classes"][0]["program"] == "none"
    assert upload(contents)["classes"] == 1
    assert (YEAR_12, "Ben") in roster(main, db)
    assert class_list(main, db) == before
    assert send("preview", contents).json()["classes"][0]["program"] == "none"


def test_the_centres_own_year_names_are_used(send, main, db):  # noqa: F811
    db.add(main.ClassYearExamModule(center_code="SYD", class_name="selective", year_name="Grade 5"))
    db.commit()
    body = send("preview", excel(booking(SELECTIVE, "Amy"))).json()
    assert body["classes"][0]["years"] == ["Grade 5"] and "Year 5" not in body["years"]


def test_clearing_undoes_the_uploads_and_nothing_else(upload, client, main, db, term):  # noqa: F811
    before = class_list(main, db)
    upload(excel(booking(SELECTIVE, "Amy"), booking(SATURDAY, "Ben")))
    upload(excel(booking(SELECTIVE, "Amy"), booking("OC - Year 4 - Sunday - 9 am to 11 am", "Cam")))
    db.add(main.SessionTopic(center_code="SYD", term_id=term.id, term_name="Term 1", category="oc",
                             class_year="Year 4", class_day="Sunday", session=1, topic="Sums"))
    db.add(main.TeachingClass(center_code="MEL", source_name="x", is_weekly=False))
    db.commit()
    students = db.query(main.Student).count()

    def clear(*who):
        return client.post("/academy-bookings/clear", json={"center_code": "SYD"},
                           headers={"Authorization": f"Bearer {main.issue_token(*who, 'x')}"})

    assert clear("teacher", "syd").status_code == 401
    assert clear("admin", "mel").status_code == 403
    assert roster(main, db)
    assert clear("admin", "syd").json() == {
        "classes": 3, "enrolments": 3, "removed_from_class_list": 1,
        "kept_in_class_list": ["oc Year 4 Sunday"],
    }
    assert not roster(main, db)
    # A class with topics stays, and so do the classes added by hand.
    assert class_list(main, db) == before | {("oc", "Year 4", "Sunday")}
    assert db.query(main.Student).count() == students
    assert [c.center_code for c in db.query(main.TeachingClass)] == ["MEL"]
    assert upload(excel(booking(SELECTIVE, "Amy")))["joined"] == 1


def test_an_answer_is_remembered(send, upload, main, db):  # noqa: F811
    contents = excel(booking(UNCLEAR, "Ben"))
    upload(contents, change={UNCLEAR: {"program": "oc", "days": ["Friday", "Monday"]}})
    item, = send("preview", contents).json()["classes"]
    assert item["checked_before"] and item["program"] == "oc" and item["days"] == ["Monday", "Friday"]
    assert {("oc", "Year 6", "Monday"), ("oc", "Year 6", "Friday")} <= class_list(main, db)


def test_a_class_turned_off_loses_its_students(upload, main, db):  # noqa: F811
    contents = excel(booking(SELECTIVE, "Amy"))
    upload(contents)
    assert upload(contents, change={SELECTIVE: {"weekly": False}})["left"] == 1


def test_the_preview_warns_how_many_would_leave(send, upload):
    upload(excel(booking(SELECTIVE, "Amy"), booking(SELECTIVE, "Ben")))
    body = send("preview", excel(booking(SATURDAY, "Zed"))).json()
    assert (body["enrolled_now"], body["leaving"]) == (2, 2)


def test_an_unfinished_review_changes_nothing(send, main, db):  # noqa: F811
    contents = excel(booking(SELECTIVE, "Amy"), booking(UNCLEAR, "Ben"))
    classes = send("preview", contents).json()["classes"]
    for sent, message in ((classes, "choose a program, year and day"), ([], "Please check the class"),
                          ("x", "could not be read")):
        response = send("save", contents, sent)
        assert response.status_code == 400 and message in response.json()["detail"]
    assert not db.query(main.TeachingClass).count()


@pytest.mark.parametrize("who, status", [
    (None, 401), (("teacher", "syd"), 401), (("student", "syd"), 401), (("admin", "gone"), 401),
    (("admin", "mel"), 403), (("admin", "boss"), 200),
])
def test_only_the_centres_admin_and_the_main_admin_may_use_it(send, client, main, who, status):  # noqa: F811
    contents = excel(booking(SELECTIVE, "Amy"))
    assert send("preview", contents, who=who).status_code == status
    item = dict(name=SELECTIVE, weekly=True, program="selective", years=["Year 5"], days=["Tuesday"])
    assert send("save", contents, [item], who=who).status_code == status
    headers = {"Authorization": f"Bearer {main.issue_token(*who, 'x')}"} if who else {}
    assert client.get("/academy-bookings/classes", params={"center_code": "SYD"},
                      headers=headers).status_code == status


def test_the_class_lists_can_be_read(upload, client, main):  # noqa: F811
    upload(excel(booking(SELECTIVE, "Ben"), booking(SELECTIVE, "Amy")))
    headers = {"Authorization": f"Bearer {main.issue_token('admin', 'syd', 'x')}"}
    found, = client.get("/academy-bookings/classes", params={"center_code": "SYD"},
                        headers=headers).json()["classes"]
    assert found["time"] == "17:00 to 20:00"
    assert [s["name"] for s in found["students"]] == ["Amy", "Ben"]
