"""Regression tests for "Share a student win" (student_wins.py).

Run with:  pytest tests/test_student_wins.py
The live check of the website's Achievement API runs only with RUN_LIVE_TESTS=1.
"""
import importlib
import os
import sys

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auth  # noqa: E402
import student_wins  # noqa: E402

SECRET = "test-secret-please-change-0123456789abcdef"
CENTRES = [{"id": 5692, "name": "Marsden Park"}, {"id": 5693, "name": "Rouse Hill"}]
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 100
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


class FakeWordPress(student_wins.WordPressClient):
    def __init__(self, can_write=True, fail_photo=False, fail_post=False):
        super().__init__("https://example.test", "bot" if can_write else "", "abcd efgh" if can_write else "")
        self.fail_photo = fail_photo
        self.fail_post = fail_post
        self.photos = []
        self.posts = []

    def list_centres(self):
        return CENTRES

    def upload_photo(self, filename, content_type, data):
        if self.fail_photo:
            raise student_wins.WordPressError("Uploading the photo failed (500)")
        self.photos.append((filename, content_type, len(data)))
        return 901

    def create_achievement(self, payload):
        if self.fail_post:
            raise student_wins.WordPressError("Saving the achievement failed (401)")
        self.posts.append(payload)
        return {"id": 77, "edit_url": "https://example.test/wp-admin/post.php?post=77&action=edit"}


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv("AUTH_TOKEN_SECRET", SECRET)
    monkeypatch.setenv("AUTH_MODE", "log")
    importlib.reload(auth)
    importlib.reload(student_wins)

    state = {"wp": FakeWordPress(), "emails": [], "email_fails": False}

    def send_email(to, subject, body, reply_to, attachments):
        if state["email_fails"]:
            raise RuntimeError("SendGrid down")
        state["emails"].append(
            {"to": to, "subject": subject, "body": body, "reply_to": reply_to, "attachments": attachments}
        )

    app = FastAPI()
    app.include_router(
        student_wins.create_router(
            send_email=send_email,
            current_year_for_centre=lambda code: 2026,
            wp_client_factory=lambda: state["wp"],
            centre_name_for_code=lambda code: {"MP01": "Marsden Park Centre"}.get(code),
        )
    )
    state["client"] = TestClient(app)
    return state


def admin_headers(kind="admin"):
    token = auth.issue_token(kind, "marsden_admin", "CENTER_ADMIN", "MP01")
    return {"Authorization": f"Bearer {token}"}


def form(**overrides):
    data = {
        "submitter_name": "Priya Admin",
        "submitter_email": "priya@example.com",
        "centre_id": "5692",
        "program": "Selective preparation",
        "student_first_name": "Aanya",
        "school_year": "6",
        "when": "",
        "achievement": "Offered a place at Penrith Selective High School",
        "consent": "true",
    }
    data.update(overrides)
    return data


# --- Who may use it -------------------------------------------------------


def test_needs_a_login(setup):
    assert setup["client"].post("/student-wins", data=form()).status_code == 401
    assert setup["client"].get("/student-wins/options").status_code == 401


def test_parents_and_students_cannot_send(setup):
    for kind in ("parent", "student", "guest"):
        r = setup["client"].post("/student-wins", data=form(), headers=admin_headers(kind))
        assert r.status_code == 403
    assert setup["wp"].posts == []


def test_teachers_can_send(setup):
    r = setup["client"].post("/student-wins", data=form(), headers=admin_headers("teacher"))
    assert r.status_code == 200


def test_options_lists_programs_and_centres(setup):
    r = setup["client"].get("/student-wins/options", headers=admin_headers())
    assert r.status_code == 200
    assert r.json()["centres"] == CENTRES
    assert "Selective preparation" in r.json()["programs"]
    # The login's centre (MP01 = "Marsden Park Centre") is preselected.
    assert r.json()["default_centre_id"] == 5692


@pytest.mark.parametrize(
    "name, expected",
    [("Marsden Park", 5692), ("rouse-hill", 5693), ("Gem Kids Rouse Hill", 5693), ("Frisco", None), (None, None)],
)
def test_match_centre(name, expected):
    assert student_wins.match_centre(CENTRES, name) == expected


# --- Happy path -----------------------------------------------------------


def test_creates_pending_achievement_and_emails_head_office(setup):
    r = setup["client"].post("/student-wins", data=form(), headers=admin_headers())
    assert r.status_code == 200
    body = r.json()
    assert body["saved_to_website"] is True and body["emailed"] is True
    assert body["message"] == "Thank you! Gem Kids will check this win and add it to the website soon."

    [post] = setup["wp"].posts
    assert post["status"] == "pending"  # never published straight away
    assert post["title"] == "Offered a place at Penrith Selective High School"
    assert post["meta"] == {
        "gk_student": "Aanya, Year 6",
        "gk_program": "Selective preparation",
        "gk_centre_id": "5692",
        "gk_when": "2026",  # blank "when" becomes the centre's current year
    }
    assert "featured_media" not in post

    [email] = setup["emails"]
    assert email["to"] == "info@gemkidsacademy.com.au"
    assert email["subject"] == "New student win to approve: Aanya, Marsden Park"
    assert email["reply_to"] == "priya@example.com"
    assert "post.php?post=77&amp;action=edit" in email["body"]
    assert "Priya Admin" in email["body"] and "marsden_admin" in email["body"]
    assert email["attachments"] == []


def test_photo_becomes_featured_image(setup):
    r = setup["client"].post(
        "/student-wins",
        data=form(),
        files={"photo": ("Aanya offer!.jpg", JPEG, "image/jpeg")},
        headers=admin_headers(),
    )
    assert r.status_code == 200
    assert setup["wp"].photos == [("Aanya-offer.jpg", "image/jpeg", len(JPEG))]
    assert setup["wp"].posts[0]["featured_media"] == 901


def test_when_is_kept_if_given(setup):
    setup["client"].post("/student-wins", data=form(when="2025"), headers=admin_headers())
    assert setup["wp"].posts[0]["meta"]["gk_when"] == "2025"


def test_email_escapes_html(setup):
    setup["client"].post(
        "/student-wins", data=form(achievement="<script>x</script> won"), headers=admin_headers()
    )
    assert "<script>" not in setup["emails"][0]["body"]


# --- Form checks ----------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"consent": ""}, "parent agrees"),
        ({"student_first_name": " "}, "first name is required"),
        ({"achievement": ""}, "achieve is required"),
        ({"submitter_email": "not-an-email"}, "email address"),
        ({"program": "Juggling"}, "choose a program"),
        ({"centre_id": "999"}, "choose a centre"),
        ({"centre_id": "abc"}, "choose a centre"),
        ({"achievement": "x" * 201}, "200 characters"),
    ],
)
def test_rejects_bad_forms(setup, overrides, message):
    r = setup["client"].post("/student-wins", data=form(**overrides), headers=admin_headers())
    assert r.status_code == 422
    assert message in r.json()["detail"]
    assert setup["wp"].posts == [] and setup["emails"] == []


def test_rejects_non_images_and_big_photos(setup):
    fake = setup["client"].post(
        "/student-wins",
        data=form(),
        files={"photo": ("evil.jpg", b"<?php echo 1; ?>", "image/jpeg")},
        headers=admin_headers(),
    )
    assert fake.status_code == 422 and "JPG, PNG or WebP" in fake.json()["detail"]

    big = setup["client"].post(
        "/student-wins",
        data=form(),
        files={"photo": ("big.png", PNG + b"0" * student_wins.MAX_PHOTO_BYTES, "image/png")},
        headers=admin_headers(),
    )
    assert big.status_code == 422 and "8 MB" in big.json()["detail"]
    assert setup["wp"].posts == []


# --- When the website or email fails --------------------------------------


def test_website_not_set_up_still_emails(setup):
    setup["wp"] = FakeWordPress(can_write=False)
    r = setup["client"].post("/student-wins", data=form(), headers=admin_headers())
    assert r.status_code == 200
    assert r.json()["saved_to_website"] is False
    assert "could not be saved to the website" in setup["emails"][0]["body"]
    assert "WP_APP_PASSWORD" in setup["emails"][0]["body"]


def test_photo_upload_failure_attaches_photo_to_email(setup):
    setup["wp"] = FakeWordPress(fail_photo=True)
    r = setup["client"].post(
        "/student-wins",
        data=form(),
        files={"photo": ("win.png", PNG, "image/png")},
        headers=admin_headers(),
    )
    assert r.status_code == 200
    assert "featured_media" not in setup["wp"].posts[0]
    assert setup["emails"][0]["attachments"] == [("win.png", "image/png", PNG)]


def test_email_failure_is_ok_when_saved(setup):
    setup["email_fails"] = True
    r = setup["client"].post("/student-wins", data=form(), headers=admin_headers())
    assert r.status_code == 200
    assert r.json()["emailed"] is False and r.json()["saved_to_website"] is True


def test_both_failing_reports_an_error(setup):
    setup["wp"] = FakeWordPress(fail_post=True)
    setup["email_fails"] = True
    r = setup["client"].post("/student-wins", data=form(), headers=admin_headers())
    assert r.status_code == 502


# --- Small helpers --------------------------------------------------------


@pytest.mark.parametrize(
    "typed, shown",
    [("6", "Year 6"), ("Year 6", "Year 6"), ("Kindy", "Kindy"), ("", "")],
)
def test_school_year_format(typed, shown):
    assert student_wins.format_school_year(typed) == shown


def test_app_password_spaces_are_removed():
    client = student_wins.WordPressClient("https://x.test/", "bot", "abcd efgh ijkl")
    assert client.app_password == "abcdefghijkl"
    assert client.can_write
    assert not student_wins.WordPressClient("https://x.test", "", "").can_write


# --- Live check of the website (RUN_LIVE_TESTS=1) -------------------------

live = pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1")


@live
def test_live_website_still_accepts_achievement_fields():
    """The website must keep exposing the fields this feature writes."""
    base = student_wins.wp_base_url()
    schema = requests.options(f"{base}/wp-json/wp/v2/gk_achievement", timeout=30).json()
    post_args = next(e["args"] for e in schema["endpoints"] if "POST" in e["methods"])
    assert "pending" in post_args["status"]["enum"]
    assert "featured_media" in post_args
    meta = post_args["meta"]["properties"]
    for key in ("gk_student", "gk_program", "gk_centre_id", "gk_when"):
        assert key in meta


@live
def test_live_website_lists_centres():
    names = {c["name"] for c in student_wins.WordPressClient(student_wins.wp_base_url()).list_centres()}
    assert {"Marsden Park", "Rouse Hill"} <= names


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        return self.responses.pop(0)

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return self.responses.pop(0)


def test_wordpress_client_requests():
    session = _Session([
        _Resp(200, [{"id": 5692, "title": {"rendered": "Marsden &amp; Park"}}]),
        _Resp(201, {"id": 901}),
        _Resp(201, {"id": 77}),
    ])
    client = student_wins.WordPressClient("https://site.test/", "bot", "ab cd", session=session)
    assert client.list_centres() == [{"id": 5692, "name": "Marsden & Park"}]
    assert client.upload_photo("win.jpg", "image/jpeg", JPEG) == 901
    saved = client.create_achievement({"title": "t", "status": "pending"})
    assert saved == {"id": 77, "edit_url": "https://site.test/wp-admin/post.php?post=77&action=edit"}

    _, url, kw = session.calls[1]
    assert url == "https://site.test/wp-json/wp/v2/media"
    assert kw["auth"] == ("bot", "abcd")
    assert kw["headers"]["Content-Disposition"] == 'attachment; filename="win.jpg"'
    _, url, kw = session.calls[2]
    assert url == "https://site.test/wp-json/wp/v2/gk_achievement"
    assert kw["json"]["status"] == "pending"


def test_wordpress_errors_are_readable():
    session = _Session([_Resp(401, {"message": "Sorry, you are not allowed to create posts."})])
    client = student_wins.WordPressClient("https://site.test", "bot", "x", session=session)
    with pytest.raises(student_wins.WordPressError, match="not allowed"):
        client.create_achievement({})
