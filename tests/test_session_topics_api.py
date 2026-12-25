"""Uploading the weekly topics file against the real app and PostgreSQL."""
import pytest

from test_center_dates_api import client, db, main  # noqa: F401  (fixtures)
from test_early_quizzes_api import term  # noqa: F401  (OC Monday, Selective Saturday, 6 weeks)

HEAD = "Category,Class Year,Class Day,Session,Topic\n"


@pytest.fixture
def upload(client, term):  # noqa: F811
    def send(text):
        contents = text if isinstance(text, bytes) else text.encode()
        return client.post(
            "/session-topics/upload",
            data={"center_code": "SYD", "term_id": term.id, "term_name": term.term_name},
            files={"file": ("topics.csv", contents, "text/csv")},
        )
    return send


@pytest.fixture
def saved(main, db):  # noqa: F811
    def read():
        db.expire_all()
        return {(t.category, t.class_day, t.session, t.topic)
                for t in db.query(main.SessionTopic).filter_by(center_code="SYD")}
    return read


def test_the_template_can_be_filled_in_and_uploaded(client, term, upload, saved):  # noqa: F811
    template = client.post("/session-topics/download-template",
                           json={"center_code": "SYD", "term_id": term.id, "term_name": term.term_name}).text
    filled = template.replace("oc,Year 5,Monday,3,", "oc,Year 5,Monday,3,Ratios")
    before = saved()
    response = upload(filled)
    assert response.status_code == 200, response.text
    assert response.json()["inserted_topics"] == 5
    assert saved() == before | {("oc", "Monday", 3, "Ratios")}


def test_files_saved_by_excel_are_read(upload, saved):
    text = HEAD + "OC,year 5,Monday,1,Sums \u2013 part 2\n"
    assert upload(text.encode("utf-8-sig")).status_code == 200
    assert saved() == {("oc", "Monday", 1, "Sums \u2013 part 2")}
    assert upload(text.encode("cp1252")).status_code == 200
    assert saved() == {("oc", "Monday", 1, "Sums - part 2")}


@pytest.mark.parametrize("text, message", [
    (HEAD + "oc,Year 5,Monday,1,Sums\noc,Year 5,Monday,,Ratios\n", 'Line 3: session ""'),
    (HEAD + "oc,Year 5,Monday,7,Sums\n", "week from 1 to 6"),
    (HEAD + "oc,Year 5,Tuesday,1,Sums\n", "oc Year 5 Tuesday is not in this term's class list"),
    (HEAD + "oc,Year 5,Monday,1,Sums\noc,Year 5,Monday,1,Ratios\n", "repeats the class and session of line 2"),
    ("Category,Class Year,Class Day,Topic\noc,Year 5,Monday,Sums\n", "no column called Session"),
    (HEAD + "oc,Year 5,Monday,1,\n", "no topics in it"),
    ("", "no column called"),
])
def test_a_file_with_a_mistake_changes_nothing(upload, saved, text, message):
    before = saved()
    response = upload(text)
    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert saved() == before and before


def test_only_the_first_problems_are_listed(upload):
    rows = "".join(f"oc,Year 5,Friday,{n % 6 + 1},Sums\n" for n in range(8))
    assert upload(HEAD + rows).json()["detail"].endswith("And 3 more.")
