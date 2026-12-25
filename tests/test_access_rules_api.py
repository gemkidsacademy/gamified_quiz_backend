"""Whose details each login may open (access_rules.py), and the limits on
login codes (login_codes.py)."""
import time
from unittest import mock

import pytest

import access_rules
import login_codes
import portal_world as world
from portal_world import AMY, BEN, MIA, Visitor, parent_of

REFUSED = 403


def not_allowed(client):
    return client.get("/auth/audit").json()["not_allowed_requests"]


@pytest.fixture
def amys_parent(main, people, client):
    return world.parent_login(main, client, AMY)


@pytest.fixture
def amy(people, client):
    return world.student_login(client, AMY)


@pytest.fixture(params=["admin", "teacher"])
def sydney_staff(request, people, client):
    return world.staff_login(client, f"SYD_{request.param}")


def super_admin(main, people, client):
    people.add(main.AdminUser(
        username="boss", password="boss-pw", full_name="Boss", role="SUPER_ADMIN",
        center_code="SYD", email="boss@example.com",
    ))
    people.commit()
    return world.staff_login(client, "boss")


# ------------------------------------------------------------------ families


def test_a_parent_opens_their_own_children_only(enforce, amys_parent):
    account = amys_parent.post("/parent/dashboard-access", email=parent_of(AMY).upper())
    assert [child["student_id"] for child in account["students"]] == [AMY]
    amys_parent.post("/parent/dashboard-access", REFUSED, email=parent_of(BEN))
    amys_parent.post("/homework-support/parent/dashboard", REFUSED, parent_email=parent_of(BEN))
    amys_parent.get(
        "/parent-teacher-interview/my-event", REFUSED, center_code="SYD", student_id=BEN)
    amys_parent.get("/notifications", REFUSED, center_code="MEL")


def test_a_parent_opens_all_their_children(enforce, main, people, amys_parent):
    people.query(main.Student).filter_by(student_id=BEN).update({"parent_email": parent_of(AMY)})
    people.commit()
    for child in (AMY, BEN):
        # 404: no interviews are set up.
        amys_parent.get(
            "/parent-teacher-interview/my-event", 404, center_code="SYD", student_id=child)


def test_a_student_opens_their_own_exams_only(enforce, amy):
    amy.get("/api/student/exam-access", student_id=AMY)
    amy.get("/api/student/exam-access", REFUSED, student_id=BEN)
    amy.post("/api/student/start-exam", REFUSED, student_id=BEN)
    # Naming someone else after yourself doesn't help.
    amy.request("GET", f"/api/student/exam-access?student_id={AMY}&student_id={BEN}", REFUSED)


@pytest.mark.parametrize("url", ["/api/exams/reading-report", "/api/exams/review-reading"])
def test_a_student_opens_their_own_sitting_only(enforce, main, people, client, url):
    exam = main.GeneratedExamReading(
        class_name="selective", class_year="Year 5", subject="reading_comprehension",
        difficulty="medium", total_questions=0, exam_json={"sections": []}, center_code="SYD",
    )
    people.add(exam)
    people.flush()
    # Sittings hold the student's row number: Amy is "1".
    sitting = main.StudentExamReading(student_id="1", exam_id=exam.id)
    people.add(sitting)
    people.commit()
    world.student_login(client, BEN).get(url, REFUSED, session_id=sitting.id)
    response = client.get(
        url, params={"session_id": sitting.id}, headers=world.student_login(client, AMY).headers)
    assert response.status_code != REFUSED


def test_a_login_from_before_the_student_left_opens_nothing(
    enforce, main, people, amy, amys_parent,
):
    people.query(main.Student).filter_by(student_id=AMY).update({"is_active": False})
    people.commit()
    amy.get("/api/student/exam-access", REFUSED, student_id=AMY)
    amys_parent.get("/notifications", REFUSED, center_code="SYD")


def test_families_cannot_use_staff_pages(enforce, amy, amys_parent):
    for family in (amy, amys_parent):
        family.get(
            "/homework-support/admin/students", REFUSED,
            center_code="SYD", class_name="selective")
        family.get("/guest/users", REFUSED)
        family.delete("/delete_student_exam_module/1", REFUSED)


def test_a_guest_only_uses_their_own_quiz(enforce, people, client):
    import auth

    guest = Visitor(client)
    guest.headers = {
        "Authorization": f"Bearer {auth.issue_token('guest', 'visitor@example.com', 'GUEST')}"}
    quiz = {"category": "Foundational", "class_year": "Year 5"}
    guest.post("/guest/current-gamified-quiz", REFUSED, contact="other@example.com", **quiz)
    guest.get("/api/student/exam-access", REFUSED, student_id=AMY)
    response = client.post(
        "/guest/current-gamified-quiz", headers=guest.headers,
        json={"contact": "visitor@example.com", **quiz})
    assert response.status_code != REFUSED


# --------------------------------------------------------------------- staff


def test_staff_open_their_own_centre_only(enforce, sydney_staff):
    students = "/homework-support/admin/students"
    sydney_staff.get(students, center_code="SYD", class_name="selective")
    sydney_staff.get(students, REFUSED, center_code="MEL", class_name="selective")
    sydney_staff.get("/students/by-center/MEL", REFUSED)
    sydney_staff.post("/leaderboard/academic-terms", REFUSED, center_code="MEL")
    sydney_staff.get(f"/api/admin/students/{MIA}", REFUSED)


def test_the_list_of_students_covers_the_admins_centre(enforce, main, people, client, sydney_staff):
    def listed(visitor):
        return {row["student_id"][:3] for row in visitor.get("/get_all_students_exam_module")}

    assert listed(sydney_staff) == {"SYD"}
    boss = super_admin(main, people, client)
    assert listed(boss) == {"SYD", "MEL"}


def test_staff_cannot_remove_another_centres_student_or_class(
    enforce, main, people, client, sydney_staff,
):
    mia = people.query(main.Student).filter_by(student_id=MIA).one().id
    sydney_staff.delete(f"/delete_student_exam_module/{mia}", REFUSED)
    [melbourne] = people.query(main.Class).filter_by(center_code="MEL").all()
    sydney_staff.request("DELETE", f"/admin/delete-class/{melbourne.id}", REFUSED, json={})


def test_a_super_admin_opens_every_centre(enforce, main, people, client):
    boss = super_admin(main, people, client)
    for code in ("SYD", "MEL"):
        boss.get("/homework-support/admin/students", center_code=code, class_name="selective")


# ------------------------------------------------------------------- rollout


def test_logging_mode_only_counts(monkeypatch, people, client):
    world.set_mode(monkeypatch, "log")
    amy = world.student_login(client, AMY)
    amy.get("/api/student/exam-access", student_id=AMY)
    assert not_allowed(client) == []
    amy.get("/api/student/exam-access", student_id=BEN)
    amy.get("/api/student/exam-access", student_id=BEN)
    # Nobody's details are in the public count.
    assert not_allowed(client) == [{
        "endpoint": "GET /api/student/exam-access", "login": "student",
        "reason": "another student", "count": 2,
    }]


def test_a_fault_in_the_check_stops_nobody_in_logging_mode(monkeypatch, people, client):
    world.set_mode(monkeypatch, "log")
    amy = world.student_login(client, AMY)
    with mock.patch.object(access_rules, "_request_fields", side_effect=RuntimeError):
        amy.get("/api/student/exam-access", student_id=AMY)


# ----------------------------------------------- the lists in access_rules.py

# Family endpoints that hold nobody's details.
NOBODYS_DETAILS = {
    "GET /api/exams/reading-content/{exam_id}",
    "GET /api/exams/reading-content-homework/{exam_id}",
    "GET /api/student/homework-reading-content/{exam_id}",
    "POST /api/ai/explain-question",
    "POST /welcome-quote",
    "POST /api/ai/explain-question-selective-reading",
}
# These read the student_id from a body without a fixed shape.
STUDENT_IN_LOOSE_BODY = {
    "POST /api/student/finish-homework-oc-mathematical-reasoning",
    "POST /api/student/finish-exam/naplan-language-conventions",
    "POST /api/student/finish-homework-exam/naplan-language-conventions",
    "POST /api/student/finish-exam/naplan-reading",
    "POST /api/student/finish-homework-exam/naplan-reading",
    "POST /api/student/finish-exam/naplan-numeracy",
    "POST /api/student/finish-homework-exam/naplan-numeracy",
}


def endpoints(main):
    """Every endpoint, with the names of what it takes."""
    found = {}
    for route in main.app.routes:
        if not hasattr(route, "dependant"):
            continue
        taken = {p.name for p in route.dependant.query_params + route.dependant.path_params}
        for body in route.dependant.body_params:
            taken |= {body.name} | set(getattr(body.field_info.annotation, "model_fields", {}))
        for method in route.methods:
            found.setdefault(f"{method} {route.path}", taken)
    return found


def test_every_listed_endpoint_exists(main):
    exists = endpoints(main)
    listed = set(access_rules.SUPER_ADMIN_ENDPOINTS)
    listed |= set(access_rules.STUDENT_BEHIND) | set(access_rules.CENTRE_BEHIND)
    for family in access_rules.FAMILY_ENDPOINTS.values():
        listed |= family
    assert listed <= set(exists)
    for table in (access_rules.STUDENT_BEHIND, access_rules.CENTRE_BEHIND):
        for endpoint, (parameter, model, column) in table.items():
            assert parameter in exists[endpoint] or exists[endpoint] == {"payload"}, endpoint
            assert hasattr(getattr(main, model), column)


def test_every_family_endpoint_says_whose_details_it_wants(main):
    """So that a new one can't be added without a way to check it."""
    exists = endpoints(main)
    names = access_rules.STUDENT_KEYS | access_rules.EMAIL_KEYS \
        | access_rules.CENTRE_KEYS | access_rules.CONTACT_KEYS
    unclear = {
        endpoint for family in access_rules.FAMILY_ENDPOINTS.values() for endpoint in family
        if not exists[endpoint] & names and endpoint not in access_rules.STUDENT_BEHIND
    }
    assert unclear == NOBODYS_DETAILS - {"POST /api/ai/explain-question"} | STUDENT_IN_LOOSE_BODY


# --------------------------------------------------------------- login codes


def ask_for_code(main, visitor, expect=200):
    with mock.patch.object(main, "send_otp_email"), \
            mock.patch.object(main, "generate_otp", return_value=123456):
        visitor.post("/send-otp", expect, email=parent_of(AMY))


def test_a_code_stops_working_after_a_few_wrong_tries(main, people, client, mode):
    visitor, email = Visitor(client), parent_of(AMY)
    ask_for_code(main, visitor)
    for guess in range(login_codes.WRONG_TRIES_PER_CODE):
        visitor.post("/verify-otp", 401, email=email, otp=str(200000 + guess))
    visitor.post("/verify-otp", 400, email=email, otp="123456")
    # The parent can still log in with a new code.
    ask_for_code(main, visitor)
    visitor.post("/verify-otp", email=email, otp="123456")


def test_a_few_typing_mistakes_are_fine(main, people, client, mode):
    visitor, email = Visitor(client), parent_of(AMY)
    ask_for_code(main, visitor)
    for guess in range(login_codes.WRONG_TRIES_PER_CODE - 1):
        visitor.post("/verify-otp", 401, email=email, otp=str(200000 + guess))
    visitor.post("/verify-otp", email=email, otp="123456")


def test_only_so_many_codes_can_be_asked_for_in_an_hour(main, people, client, mode):
    visitor = Visitor(client)
    for _ in range(login_codes.CODES_PER_HOUR):
        ask_for_code(main, visitor)
    ask_for_code(main, visitor, expect=429)
    later = time.time() + 3601
    with mock.patch.object(login_codes.time, "time", return_value=later):
        ask_for_code(main, visitor)


def test_guest_codes_have_the_same_limit(main, people, client, mode):
    visitor, contact = Visitor(client), "visitor@example.com"
    with mock.patch.object(main, "send_otp_email"), \
            mock.patch.object(main, "generate_otp", return_value=123456):
        visitor.post("/guest/send-otp", contact=contact, contact_method="email",
                     full_name="Visitor", category="Foundational", class_year="Year 5")
    for guess in range(login_codes.WRONG_TRIES_PER_CODE):
        visitor.post("/guest/verify-otp", 401, contact=contact, otp=str(200000 + guess))
    visitor.post("/guest/verify-otp", 400, contact=contact, otp="123456")
