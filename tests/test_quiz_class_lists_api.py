"""Manage Quiz and quiz generation use the signed-in person's own centre.

Runs the real app against PostgreSQL, like test_center_dates_api.py.
"""
import json
from datetime import date
from types import SimpleNamespace
from unittest import mock

import pytest

from test_center_dates_api import (  # noqa: F401  (fixtures)
    client, db, main, saturday_morning,
)

# Centre: its weeks in the term and its classes (category, year, day).
CLASSES = {
    "MP001": (10, [
        ("Selective", "Year 5", "Saturday"),
        ("OC", "Year 4", "Monday"),
    ]),
    "DAL": (8, [
        ("Selective", "Year 5", "Friday"),
        ("Selective", "Year 6", "Tuesday"),
        ("NAPLAN", "Year 3", "Wednesday"),
    ]),
}


@pytest.fixture
def people(main, db, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-that-is-long-enough-1234")
    db.add(main.Center(
        center_code="MP001", center_name="MP001", time_zone="Australia/Sydney",
    ))
    # SYD has staff but no term yet.
    for centre in ("MP001", "DAL", "SYD"):
        db.add(main.CenterTeacher(
            username=f"{centre}-teacher", password="pass", full_name="Teacher",
            center_code=centre,
        ))
        db.add(main.AdminUser(
            username=f"{centre}-admin", password="pass", full_name="Admin",
            role="CENTER_ADMIN", center_code=centre, email=f"{centre}@example.com",
        ))
    for centre, (weeks, classes) in CLASSES.items():
        # Both terms begin on Saturday 12 Dec. At the tests' frozen moment
        # Sydney is in week 2, while Dallas is still on the last day of week 1.
        term = main.AcademicTerm(
            center_code=centre, term_name="Term 1", start_date=date(2026, 12, 12),
            end_date=date(2027, 3, 1), number_of_weeks=weeks, is_active=True,
        )
        db.add(term)
        db.flush()
        for category, year, day in classes:
            db.add(main.ClassConfiguration(
                center_code=centre, term_id=term.id, term_name="Term 1",
                category=category, class_year=year, class_day=day,
            ))
    db.commit()


def login(client, username):  # noqa: F811
    response = client.post(
        "/login-exam-module", json={"student_id": username, "password": "pass"}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def lists(client, headers):  # noqa: F811
    """What the drop-downs offer: every class, and the weeks of the term."""
    def ask(method, path, **body):
        response = client.request(
            method, f"/admin/gamified/{path}", json=body or None, headers=headers
        )
        assert response.status_code == 200, response.text
        return response.json()

    classes = [
        (category, year, day)
        for category in ask("GET", "categories")["categories"]
        for year in ask("POST", "class-years", category=category)["class_years"]
        for day in ask(
            "POST", "class-days", category=category, class_year=year
        )["class_days"]
    ]
    return len(ask("GET", "sessions")["sessions"]), sorted(classes)


def expected(centre):
    weeks, classes = CLASSES[centre]
    return weeks, sorted(classes)


@pytest.mark.parametrize("role", ["teacher", "admin"])
@pytest.mark.parametrize("centre", CLASSES)
def test_staff_see_their_own_centres_classes(client, people, centre, role):  # noqa: F811
    assert lists(client, login(client, f"{centre}-{role}")) == expected(centre)


def test_without_a_centre_the_lists_stay_as_they_were(client, main, people):  # noqa: F811
    assert lists(client, {}) == expected("MP001")
    token = main.issue_token("guest", "guest@example.com", "GUEST")
    assert lists(client, {"Authorization": f"Bearer {token}"}) == expected("MP001")


def test_a_centre_without_a_term_gets_no_other_centres_classes(client, people):  # noqa: F811
    response = client.get(
        "/admin/gamified/categories", headers=login(client, "SYD-teacher")
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "No active academic term found."


@pytest.mark.parametrize("centre,day,week", [("MP001", "Saturday", 2), ("DAL", "Friday", 1)])
def test_a_generated_quiz_belongs_to_the_admins_centre(
    client, main, db, people, saturday_morning, centre, day, week,  # noqa: F811
):
    quiz = {"questions": [{
        "question": "1 + 1?", "options": ["1", "2", "3", "4"], "answer": "2",
    }]}
    reply = SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content=json.dumps(quiz)))
    ])
    headers = login(client, f"{centre}-admin")
    chosen = {"category": "Selective", "class_year": "Year 5", "class_day": day}
    with mock.patch.object(main, "client") as openai:
        openai.chat.completions.create.return_value = reply
        response = client.post(
            "/admin/gamified/generate-quiz", headers=headers,
            json={**chosen, "topic": "Sums", "activity_type": "Riddle"},
        )
    assert response.status_code == 200, response.text

    saved = db.query(main.GeneratedGamifiedQuiz).all()
    assert [(q.center_code, q.session) for q in saved] == [(centre, week)]
    # Manage Quiz then finds it with the same choices.
    found = client.get(
        "/gamified-quiz/manage", params={"center_code": centre, **chosen}, headers=headers
    )
    assert found.status_code == 200
    assert found.json()["id"] == saved[0].id
