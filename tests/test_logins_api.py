"""Everyone can log in, and what happens to requests without a login.

Runs the real app against PostgreSQL (see conftest.py). Token checking has two
settings on the live server: "log" only counts requests without a valid token,
"enforce" refuses them. Logins must work the same in both.
"""
from unittest import mock

import pytest

import portal_world as world
from portal_world import AMY, BEN, GONE, Visitor, parent_of, set_mode


def claims(visitor):
    import auth

    token = auth.decode_token(visitor.account["access_token"])
    return token["kind"], token["sub"], token["role"], token["center_code"]


# ---------------------------------------------------------------- logging in


@pytest.mark.parametrize("url", ["/login-exam-module", "/student-login"])
def test_student_logs_in(people, client, mode, url):
    student = world.student_login(client, AMY, url)
    details = student.account.get("student", student.account)
    assert details["student_id"] == AMY
    assert claims(student) == ("student", AMY, "STUDENT", "SYD")


def test_parent_logs_in_with_an_emailed_code(main, people, client, mode):
    parent = world.parent_login(main, client, AMY)
    assert parent.account["student"]["student_id"] == AMY
    assert claims(parent) == ("parent", parent_of(AMY), "PARENT", "SYD")


@pytest.mark.parametrize("username,role,kind", [
    ("SYD_admin", "CENTER_ADMIN", "admin"),
    ("SYD_teacher", "TEACHER", "teacher"),
])
def test_staff_log_in_to_the_portal(people, client, mode, username, role, kind):
    staff = world.staff_login(client, username)
    account = staff.account["interview_admin"]
    assert (account["role"], account["center_code"]) == (role, "SYD")
    assert claims(staff) == (kind, username, role, "SYD")


@pytest.mark.parametrize("username,user_type", [
    ("SYD_admin", "CENTER_ADMIN"), ("SYD_teacher", "CENTER_TEACHER"),
])
def test_staff_log_in_to_the_exam_site(people, client, mode, username, user_type):
    account = Visitor(client).post(
        "/login-exam-module", student_id=username,
        password=username.replace("_", "-") + "-pw",
    )
    assert (account["user_type"], account["center_code"]) == (user_type, "SYD")
    assert account["access_token"]


# ------------------------------------------------------------ refused logins


@pytest.mark.parametrize("url,user_field", [
    ("/login-exam-module", "student_id"),
    ("/student-login", "student_id"),
    ("/interview-booking/admin/login", "username"),
])
@pytest.mark.parametrize("user", [AMY, "SYD_admin", "SYD_teacher", "nobody"])
def test_wrong_password_is_refused(people, client, mode, url, user_field, user):
    body = Visitor(client).post(url, 401, **{user_field: user, "password": "wrong"})
    assert "access_token" not in body


def test_students_cannot_use_the_staff_login(people, client, mode):
    Visitor(client).post(
        "/interview-booking/admin/login", 401, username=AMY, password=f"{AMY}-pw",
    )


@pytest.mark.parametrize("url", ["/login-exam-module", "/student-login"])
def test_student_who_left_cannot_log_in(people, client, mode, url):
    Visitor(client).post(url, 401, student_id=GONE, password=f"{GONE}-pw")


def test_parent_of_a_student_who_left_cannot_get_a_code(main, people, client, mode):
    with mock.patch.object(main, "send_otp_email") as send:
        Visitor(client).post("/send-otp", 404, email=parent_of(GONE))
    send.assert_not_called()


def test_a_code_sent_before_the_student_left_does_not_work(main, people, client, mode):
    visitor, email = Visitor(client), parent_of(AMY)
    with mock.patch.object(main, "send_otp_email"), \
            mock.patch.object(main, "generate_otp", return_value=123456):
        visitor.post("/send-otp", email=email)
    people.query(main.Student).filter_by(student_id=AMY).update({"is_active": False})
    people.commit()
    visitor.post("/verify-otp", 404, email=email, otp="123456")


def test_a_parent_with_another_active_child_still_logs_in(main, people, client, mode):
    people.query(main.Student).filter_by(student_id=GONE).update({"parent_email": parent_of(AMY)})
    people.commit()
    parent = world.parent_login(main, client, AMY)
    assert parent.account["student"]["student_id"] == AMY


def test_code_is_only_sent_to_a_known_email(main, people, client, mode):
    with mock.patch.object(main, "send_otp_email") as send:
        Visitor(client).post("/send-otp", 404, email="stranger@example.com")
    send.assert_not_called()


def test_code_must_match_be_fresh_and_works_once(main, people, client, mode):
    visitor, email = Visitor(client), parent_of(AMY)
    visitor.post("/verify-otp", 400, email=email, otp="123456")  # none asked for yet

    with mock.patch.object(main, "send_otp_email"), \
            mock.patch.object(main, "generate_otp", return_value=123456):
        visitor.post("/send-otp", email=email)
        visitor.post("/verify-otp", 401, email=email, otp="654321")
        visitor.post("/verify-otp", email=email, otp="123456")
        visitor.post("/verify-otp", 400, email=email, otp="123456")

        visitor.post("/send-otp", email=email)
        main.otp_store[email]["expiry"] -= 301
        visitor.post("/verify-otp", 400, email=email, otp="123456")


def test_one_parents_code_does_not_open_another_account(main, people, client, mode):
    with mock.patch.object(main, "send_otp_email"), \
            mock.patch.object(main, "generate_otp", side_effect=[111111, 222222]):
        for student in (AMY, BEN):
            Visitor(client).post("/send-otp", email=parent_of(student))
    Visitor(client).post("/verify-otp", 401, email=parent_of(BEN), otp="111111")


def test_parent_email_can_be_typed_in_capitals(main, people, client, mode):
    with mock.patch.object(main, "send_otp_email"):
        Visitor(client).post("/send-otp", email=parent_of(AMY).upper())


# -------------------------------------------------- requests without a login

# Everything that answers without a login once blocking is on. Adding to this
# list means that anyone on the internet can call it.
OPEN_TO_EVERYONE = {
    "POST /student-login", "POST /login-exam-module", "POST /login",
    "POST /send-otp", "POST /verify-otp", "POST /interview-booking/admin/login",
    "GET /guest/login-options", "POST /guest/send-otp",
    "POST /guest/verify-otp",
    "GET /", "GET /up",
}


def all_endpoints(main):
    for route in main.app.routes:
        for method in getattr(route, "methods", None) or ():
            if method != "HEAD":
                yield method, route.path


def test_blocking_covers_every_endpoint_except_the_logins(main, people, client, enforce):
    """Checks every endpoint, so a new one is covered from the day it is added."""
    import auth

    answers_without_login = set()
    checked = 0
    for method, path in all_endpoints(main):
        checked += 1
        if auth.is_public(path):
            answers_without_login.add(f"{method} {path}")
            continue
        response = client.request(method, path.replace("{", "").replace("}", ""))
        assert response.status_code == 401, f"{method} {path}: {response.status_code}"
        assert response.json() == {"detail": "Not authenticated"}
    assert checked > 500
    assert answers_without_login <= OPEN_TO_EVERYONE


def test_logging_mode_lets_a_request_without_a_login_through_and_counts_it(
    people, client, monkeypatch,
):
    set_mode(monkeypatch, "log")
    visitor = Visitor(client)
    visitor.get("/notifications", center_code="SYD")
    report = visitor.get("/auth/audit")
    assert report["mode"] == "log"
    assert report["tokenless_requests"] == [{"endpoint": "GET /notifications", "count": 1}]


def test_a_login_is_enough_once_blocking_is_on(main, people, client, enforce):
    for visitor in (
        world.parent_login(main, client, AMY),
        world.staff_login(client, "SYD_admin"),
        world.staff_login(client, "SYD_teacher"),
    ):
        visitor.get("/notifications", center_code="SYD")
    world.student_login(client, AMY).get("/api/student/exam-access", student_id=AMY)
    assert visitor.get("/auth/audit")["tokenless_requests"] == []


def test_a_changed_or_expired_login_is_refused_once_blocking_is_on(
    people, client, enforce, monkeypatch,
):
    student = world.student_login(client, AMY)
    good = student.headers["Authorization"]
    head, body, signature = good.split(".")
    student.headers["Authorization"] = ".".join((head, body, signature[::-1]))
    student.get("/notifications", 401, center_code="SYD")

    import auth

    monkeypatch.setattr(auth, "_ttl_seconds", lambda: -60)
    world.student_login(client, AMY).get("/notifications", 401, center_code="SYD")
