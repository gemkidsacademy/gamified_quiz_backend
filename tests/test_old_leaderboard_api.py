"""The old leaderboard page is retired; teachers use the exam site's one."""
from test_center_dates_api import client, main  # noqa: F401  (fixtures)


def test_old_leaderboard_list_is_gone(client):  # noqa: F811
    response = client.get("/api/leaderboard/accumulative/Year 1?day=Monday")
    assert response.status_code == 404


def test_exam_site_leaderboard_still_answers(client):  # noqa: F811
    response = client.post("/leaderboard", json={
        "center_code": "NONE", "calendar_year": 2026, "class_year": "Year 1",
        "term_id": 1, "session": None, "category": "Foundational",
        "class_day": "Monday",
    })
    assert response.status_code == 200, response.text
    assert response.json() == []
