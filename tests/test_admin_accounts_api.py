"""Only a super admin can manage centres, centre admins and centre teachers.

Runs the real app against PostgreSQL, like test_center_dates_api.py.
"""
import pytest

from test_center_dates_api import client, db, main  # noqa: F401  (fixtures)

ADMIN = {
    "username": "newadmin", "center_code": "SYD", "admin_name": "New Admin",
    "email": "new@example.com", "phone_number": "1", "password": "new-pass",
}
TEACHER = {
    "username": "t1", "password": "t-pass", "full_name": "Teacher One",
    "center_code": "SYD", "email": "t1@example.com", "phone_number": "1",
}
CENTRE = {
    "center_code": "NEW", "center_name": "New", "address": "1 St",
    "phone_number": "1", "email": "c@example.com",
    "time_zone": "Australia/Sydney", "status": "active",
}
ENDPOINTS = [
    ("GET", "/center-admin/get-all-center-admins", None),
    ("POST", "/center-admin/add-center-admin", ADMIN),
    ("PUT", "/center-admin/update-center-admin/2", ADMIN),
    ("DELETE", "/center-admin/delete-center-admin/2", None),
    ("GET", "/get-all-center-teachers", None),
    ("POST", "/center-teacher/add-center-teacher", TEACHER),
    ("PUT", "/update-center-teacher/1", TEACHER),
    ("DELETE", "/delete-center-teacher/1", None),
    ("POST", "/centers/add-center", CENTRE),
    ("PUT", "/centers/update-center/SYD", CENTRE),
    ("DELETE", "/centers/delete-center/SYD", None),
]
each_endpoint = pytest.mark.parametrize("method,url,body", ENDPOINTS)


@pytest.fixture
def people(main, db, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    for username, role in (("boss", "SUPER_ADMIN"), ("centre", "CENTER_ADMIN")):
        db.add(main.AdminUser(
            username=username, password="pass", full_name=username, role=role,
            center_code="SYD", email=f"{username}@example.com",
        ))
    db.commit()


def login(client, username):  # noqa: F811
    response = client.post(
        "/login-exam-module", json={"student_id": username, "password": "pass"}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.mark.parametrize("mode", ["off", "log", "enforce"])
@each_endpoint
def test_needs_a_login(client, people, monkeypatch, mode, method, url, body):  # noqa: F811
    monkeypatch.setenv("AUTH_MODE", mode)
    assert client.request(method, url, json=body).status_code == 401


@each_endpoint
def test_refuses_other_logins(client, main, people, method, url, body):  # noqa: F811
    headers = login(client, "centre")
    assert client.request(method, url, json=body, headers=headers).status_code == 403
    for kind in ("student", "parent", "teacher", "guest"):
        # A student whose id happens to match the super admin's username.
        token = main.issue_token(kind, "boss", "SUPER_ADMIN", "SYD")
        headers = {"Authorization": f"Bearer {token}"}
        assert client.request(method, url, json=body, headers=headers).status_code == 401


def test_super_admin_manages_centre_admins(client, people):  # noqa: F811
    boss = login(client, "boss")
    added = client.post("/center-admin/add-center-admin", json=ADMIN, headers=boss)
    assert added.status_code == 200, added.text
    admin_id = added.json()["admin"]["id"]

    listed = client.get("/center-admin/get-all-center-admins", headers=boss).json()
    assert {a["username"] for a in listed["admins"]} == {"centre", "newadmin"}
    assert all("password" not in a for a in listed["admins"])

    changed = client.put(
        f"/center-admin/update-center-admin/{admin_id}",
        json={**ADMIN, "password": "changed"}, headers=boss,
    )
    assert changed.status_code == 200
    for password, status in (("new-pass", 401), ("changed", 200)):
        response = client.post(
            "/login-exam-module", json={"student_id": "newadmin", "password": password}
        )
        assert response.status_code == status

    url = f"/center-admin/delete-center-admin/{admin_id}"
    assert client.delete(url, headers=boss).status_code == 200
    listed = client.get("/center-admin/get-all-center-admins", headers=boss).json()
    assert {a["username"] for a in listed["admins"]} == {"centre"}


def test_super_admin_manages_teachers_and_centres(client, people):  # noqa: F811
    boss = login(client, "boss")
    assert client.post("/center-teacher/add-center-teacher", json=TEACHER, headers=boss).status_code == 200
    teachers = client.get("/get-all-center-teachers", headers=boss).json()["teachers"]
    assert [t["username"] for t in teachers] == ["t1"]
    teacher_url = f"center-teacher/{teachers[0]['id']}"
    assert client.put(f"/update-{teacher_url}", json=TEACHER, headers=boss).status_code == 200
    assert client.delete(f"/delete-{teacher_url}", headers=boss).status_code == 200

    assert client.post("/centers/add-center", json=CENTRE, headers=boss).status_code == 200
    assert client.put("/centers/update-center/NEW", json=CENTRE, headers=boss).status_code == 200
    assert client.delete("/centers/delete-center/NEW", headers=boss).status_code == 200


def test_a_new_centre_starts_with_the_quiz_scheduler_on(client, main, db, people):  # noqa: F811
    boss = login(client, "boss")
    before = db.query(main.SchedulerConfiguration).count()

    def settings():
        body = client.post(
            "/scheduler/configuration/load", json={"center_code": "NEW"}, headers=boss).json()
        return body["configuration"]

    dallas = {**CENTRE, "time_zone": "America/Chicago"}
    assert client.post("/centers/add-center", json=dallas, headers=boss).status_code == 200
    on = settings()
    assert (on["scheduler_enabled"], on["run_time"], on["timezone"]) == (True, "18:00", "America/Chicago")
    assert db.query(main.SchedulerConfiguration).count() == before + 1  # other centres are untouched

    # A centre added again keeps what its admin chose.
    client.post("/scheduler/configuration", headers=boss, json={
        "center_code": "NEW", "scheduler_enabled": False, "run_time": "09:30", "timezone": ""})
    assert client.delete("/centers/delete-center/NEW", headers=boss).status_code == 200
    assert client.post("/centers/add-center", json=dallas, headers=boss).status_code == 200
    again = settings()
    assert (again["scheduler_enabled"], again["run_time"]) == (False, "09:30")


def test_deleting_an_admin_ends_their_login(client, main, db, people):  # noqa: F811
    boss = login(client, "boss")
    db.query(main.AdminUser).filter_by(username="boss").delete()
    db.commit()
    response = client.get("/center-admin/get-all-center-admins", headers=boss)
    assert response.status_code == 401


def portal_login(client, username, password="pass"):  # noqa: F811
    response = client.post(
        "/interview-booking/admin/login", json={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_super_admin_logs_in_to_the_portal(client, people):  # noqa: F811
    for username, role in (("boss", "SUPER_ADMIN"), ("centre", "CENTER_ADMIN")):
        body = portal_login(client, username)
        assert body["interview_admin"]["role"] == role
        headers = {"Authorization": f"Bearer {body['access_token']}"}
        allowed = client.get("/health-dashboard", headers=headers).status_code
        assert allowed == (200 if role == "SUPER_ADMIN" else 403)
    wrong = client.post(
        "/interview-booking/admin/login", json={"username": "boss", "password": "wrong"}
    )
    assert wrong.status_code == 401


def test_portal_login_opens_the_exam_site(client, main, db, people):  # noqa: F811
    db.add(main.CenterTeacher(
        username="tom", password="pass", full_name="Tom", center_code="SYD"))
    db.commit()
    for username in ("boss", "centre", "tom"):
        token = portal_login(client, username)["access_token"]
        session = client.get(
            "/exam-module/staff-session", headers={"Authorization": f"Bearer {token}"})
        assert session.status_code == 200
        login_body = client.post(
            "/login-exam-module", json={"student_id": username, "password": "pass"}).json()
        login_body.pop("access_token")
        assert session.json() == login_body


def test_exam_staff_session_refuses_everyone_else(client, main, db, people):  # noqa: F811
    url = "/exam-module/staff-session"
    assert client.get(url).status_code == 401
    for kind in ("student", "parent", "guest", "service"):
        headers = {"Authorization": f"Bearer {main.issue_token(kind, 'boss', 'SUPER_ADMIN')}"}
        assert client.get(url, headers=headers).status_code == 401
    headers = {"Authorization": f"Bearer {portal_login(client, 'centre')['access_token']}"}
    db.query(main.AdminUser).filter_by(username="centre").delete()
    db.commit()
    assert client.get(url, headers=headers).status_code == 401
