"""Weekly topics for all terms, against the real app and PostgreSQL."""
import io
from datetime import date

import pytest
from openpyxl import load_workbook

from test_center_dates_api import client, db, main  # noqa: F401  (fixtures)
from test_early_quizzes_api import term  # noqa: F401  (OC Monday, Selective Saturday, 6 weeks)
from test_weekly_topics import Workbook

HEAD = ("Term", "Program", "Class year", "Only this day", "Week 1", "Week 2", "Week 3")


@pytest.fixture(autouse=True)
def people(main, db, term, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret-please-change-0123456789abcdef")
    for name, role, code in (("syd", "CENTER_ADMIN", "SYD"), ("mel", "CENTER_ADMIN", "MEL"),
                             ("boss", "SUPER_ADMIN", None)):
        db.add(main.AdminUser(username=name, password="x", full_name=name, role=role, center_code=code))
    if not db.query(main.Center).filter_by(center_code="MEL").first():
        db.add(main.Center(center_code="MEL", center_name="Melbourne", time_zone="Australia/Melbourne"))
    db.commit()


@pytest.fixture
def call(main, client):  # noqa: F811
    def send(method, path, who="syd", kind="admin", status=200, **more):
        headers = {"Authorization": f"Bearer {main.issue_token(kind, who, 'x')}"} if who else {}
        response = client.request(method, f"/weekly-topics{path}", headers=headers, **more)
        assert response.status_code == status, response.text
        return response
    return send


def excel(*rows):
    book = Workbook()
    for row in (HEAD, *rows):
        book.active.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


@pytest.fixture
def upload(call):
    def send(contents, save=True, **more):
        return call("POST", "/upload", data={"center_code": "SYD", "save": str(save)},
                    files={"file": ("topics.xlsx", contents)}, **more).json()
    return send


@pytest.fixture
def current(call):
    def read(centre="SYD", who="syd"):
        return call("GET", f"?center_code={centre}", who).json()["terms"]
    return read


@pytest.fixture
def melbourne(main, db):  # noqa: F811
    """Melbourne's Term 1, with an OC class on Fridays and no topics."""
    row = main.AcademicTerm(center_code="MEL", term_name="Term 1", start_date=date(2027, 1, 28),
                            end_date=date(2027, 4, 1), number_of_weeks=9, is_active=True)
    db.add(row)
    db.flush()
    for name, day in (("OC", "Friday"), ("NAPLAN", "Monday")):
        db.add(main.ClassConfiguration(center_code="MEL", term_id=row.id, term_name="Term 1",
                                       category=name, class_year="Year 5", class_day=day))
    db.commit()
    return row.id


def test_the_download_can_be_uploaded_again(call, upload, term):  # noqa: F811
    response = call("GET", f"/file?center_code=SYD&term_id={term.id}")
    sheet = load_workbook(io.BytesIO(response.content)).active
    assert [cell.value for cell in sheet[6]][:6] == ["Term 1 2026", "oc", "Year 5", None, "Sums", "Sums"]
    assert upload(response.content)["terms"] == [
        {"term": "Term 1", "added": 0, "changed": [], "quizzes_made": 0, "new_classes": []}]


def test_the_check_says_what_changes_and_saves_nothing(upload, current, main, db, term):  # noqa: F811
    db.add(main.GeneratedGamifiedQuiz(
        center_code="SYD", term_id=term.id, term_name="Term 1", category="oc", class_year="Year 5",
        class_day="Monday", session=1, activity_type="Mini Quiz", topic="Sums",
        quiz_json={}))
    db.commit()
    before = current()
    contents = excel(("Term 1", "OC", "Year 5", None, "Angles", None, "Ratios"),
                     ("Term 1", "OC", "Year 5", "Friday", "Area"))
    # The new Friday class is only for the line with that day.
    expected = [{
        "term": "Term 1", "added": 2, "quizzes_made": 1, "new_classes": ["oc Year 5 Friday"],
        "changed": [{"class": "oc Year 5 Monday", "week": 1, "old": "Sums", "new": "Angles"}],
    }]
    assert upload(contents, save=False) == {"saved": False, "terms": expected}
    assert current() == before
    assert upload(contents) == {"saved": True, "terms": expected}
    lines = {(line["program"], *line["days"]): line["topics"][:3] for line in current()[0]["lines"]}
    assert lines == {("oc", "Monday"): ["Angles", "Sums", "Ratios"], ("oc", "Friday"): ["Area", "", ""],
                     ("selective", "Saturday"): ["Sums", "Sums", ""]}


def test_a_file_with_a_mistake_changes_nothing(upload, current):
    before = current()
    answer = upload(excel(("Term 1", "OC", "Year 5", None, "Angles"), ("Term 9", "OC", "Year 5", None, "Sums")),
                    status=400)
    assert "Line 3" in answer["detail"]
    assert current() == before


def test_topics_wait_until_the_centre_admin_has_seen_them(upload, current, call):
    assert current()[0]["ended"] is False
    # The four that were there before, and then one the centre admin uploads.
    assert len(current()[0]["to_confirm"]) == 4
    upload(excel(("Term 1", "OC", "Year 5", None, None, None, "Ratios")))
    seen = current()[0]["to_confirm"]
    assert len(seen) == 4
    assert call("POST", "/confirm", json={"center_code": "SYD", "topic_ids": seen}).json() == {"confirmed": 4}
    assert current()[0]["to_confirm"] == []

    # A main admin's change has to be confirmed; saving the same again has not.
    upload(excel(("Term 1", "OC", "Year 5", None, "Sums", "Area", "Ratios")), who="boss")
    term = current()[0]
    assert len(term["to_confirm"]) == 1
    assert [line["to_confirm"] for line in term["lines"]] == [[2], []]


def test_one_topic_can_be_changed_or_removed(call, current, term):  # noqa: F811
    def edit(topic, status=200, **more):
        return call("POST", "/edit", status=status, json={
            "center_code": "SYD", "term_id": term.id, "program": "oc", "year": "Year 5",
            "days": ["Monday"], "week": 1, "topic": topic, **more})

    edit(" Angles  and lines ")
    line = current()[0]["lines"][0]
    assert line["topics"][:2] == ["Angles and lines", "Sums"] and line["to_confirm"] == [2]
    edit("")
    edit("")
    assert current()[0]["lines"][0]["topics"][:2] == ["", "Sums"]
    edit("Sums", days=["Sunday"], status=404)
    edit("Sums", week=7, status=404)


def test_copying_from_another_centre(call, current, term, melbourne):  # noqa: F811
    centres = call("GET", "/centres?center_code=MEL", "mel").json()["centres"]
    assert centres == [{"center_code": "SYD", "name": centres[0]["name"], "terms": [
        {"id": term.id, "name": "Term 1", "year": 2026, "topics": 4}]}]
    ask = {"center_code": "MEL", "from_center_code": "SYD",
           "terms": [{"from_term_id": term.id, "to_term_id": melbourne}]}
    expected = [{"term": "Term 1", "copied": 2, "kept": 0, "without": ["NAPLAN Year 5 Monday"]}]
    assert call("POST", "/copy", "mel", json=ask).json() == {"saved": False, "terms": expected}
    assert current("MEL", "mel")[0]["topics"] == 0
    assert call("POST", "/copy", "mel", json={**ask, "save": True}).json() == {"saved": True, "terms": expected}
    copied = current("MEL", "mel")[0]
    assert copied["lines"][1]["topics"][:3] == ["Sums", "Sums", ""]
    # They were copied by the centre admin, but not read yet.
    assert len(copied["to_confirm"]) == 2
    assert call("POST", "/copy", "mel", json={**ask, "save": True}).json()["terms"][0]["copied"] == 0
    # Never into another centre, nor into another centre's term.
    call("POST", "/copy", "syd", json=ask, status=403)
    call("POST", "/copy", "syd", status=404, json={**ask, "center_code": "SYD"})


@pytest.mark.parametrize("who, kind, status", [
    (None, None, 401), ("syd", "teacher", 401), ("mel", "admin", 403), ("boss", "admin", 200)])
def test_only_the_centres_admin_or_a_main_admin(call, upload, term, who, kind, status):  # noqa: F811
    more = dict(who=who, kind=kind, status=status)
    call("GET", "?center_code=SYD", **more)
    call("GET", f"/file?center_code=SYD&term_id={term.id}", **more)
    call("GET", "/centres?center_code=SYD", **more)
    call("POST", "/confirm", json={"center_code": "SYD", "topic_ids": []}, **more)
    call("POST", "/edit", **more, json={"center_code": "SYD", "term_id": term.id, "program": "oc",
                                        "year": "Year 5", "days": ["Monday"], "week": 1, "topic": "Sums"})
    upload(excel(("Term 1", "OC", "Year 5", None, "Sums")), **more)
