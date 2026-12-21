"""Regression tests for the social media routine (social_media.py).

Run with:  pytest tests/test_social_media.py
Uses an in-memory SQLite database and a fake storage bucket.
"""
import importlib
import os
import sys
from datetime import date, datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auth  # noqa: E402
import social_media as sm  # noqa: E402

SECRET = "test-secret-please-change-0123456789abcdef"
CENTRES = {
    "BE01": "Australia/Melbourne",
    "RH01": "Australia/Sydney",
    "DAL01": "America/Chicago",
}


class FakeStorage(sm.Storage):
    def __init__(self):
        self.files = {}
        self.deleted = []

    def upload_link(self, key, content_type):
        return f"https://bucket.test/put/{key}"

    def view_link(self, key):
        return f"https://bucket.test/get/{key}"

    def size_of(self, key):
        return self.files.get(key)

    def delete(self, key):
        self.deleted.append(key)
        self.files.pop(key, None)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("AUTH_TOKEN_SECRET", SECRET)
    monkeypatch.setenv("SOCIAL_HEAD_OFFICE_USERNAMES", "gem, Krish")
    importlib.reload(auth)

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    sm.SocialBase.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    storage = FakeStorage()
    clock = {"now": datetime(2027, 1, 11, 1, 0)}  # Mon 11 Jan, 12 pm in Melbourne

    app = FastAPI()
    app.include_router(
        sm.create_router(
            session_factory=Session,
            time_zone_for_centre=lambda db, code: CENTRES.get(code, "Australia/Sydney"),
            list_centres=lambda db: [{"center_code": c, "center_name": c} for c in CENTRES],
            storage_factory=lambda: storage,
            now=lambda: clock["now"],
        )
    )
    client = TestClient(app)

    def headers(username, center=None, kind="admin", role="CENTER_ADMIN"):
        token = auth.issue_token(kind, username, role, center)
        return {"Authorization": f"Bearer {token}"}

    return {
        "client": client,
        "storage": storage,
        "clock": clock,
        "Session": Session,
        "be": headers("dhiren", "BE01"),
        "rh": headers("rouse", "RH01"),
        "ho": headers("gem", "HO"),
        "teacher": headers("t1", "BE01", kind="teacher", role="TEACHER"),
    }


def upload(env, who="be", shows_children=False, consent=False, size=1000, content_type="image/jpeg", **extra):
    c = env["client"]
    body = {
        "brand": "RoboThink",
        "content_type": content_type,
        "size_bytes": size,
        "filename": "IMG 1.jpg",
        "note": "Robotics comp",
        "shows_children": shows_children,
        "consent_confirmed": consent,
        **extra,
    }
    r = c.post("/social/uploads/start", json=body, headers=env[who])
    assert r.status_code == 200, r.text
    started = r.json()
    key = started["upload_url"].split("/put/")[1]
    env["storage"].files[key] = size
    r = c.post(f"/social/uploads/{started['upload_id']}/finish", headers=env[who])
    assert r.status_code == 200, r.text
    return r.json()


# -- access ----------------------------------------------------------------


def test_switched_off_without_login_checks(env, monkeypatch):
    monkeypatch.delenv("AUTH_TOKEN_SECRET")
    r = env["client"].get("/social/summary")
    assert r.status_code == 503


def test_needs_a_login(env):
    assert env["client"].get("/social/summary").status_code == 401


def test_teachers_cannot_use_it(env):
    assert env["client"].get("/social/summary", headers=env["teacher"]).status_code == 403


def test_centre_cannot_see_another_centre(env):
    up = upload(env, "be")
    c = env["client"]
    assert c.get("/social/uploads?center_code=BE01", headers=env["rh"]).status_code == 403
    assert c.get("/social/uploads", headers=env["rh"]).json()["uploads"] == []
    assert c.delete(f"/social/uploads/{up['id']}", headers=env["rh"]).status_code == 404


def test_head_office_from_railway_variable(env):
    r = env["client"].get("/social/summary", headers=env["ho"])
    assert r.json()["head_office"] is True
    assert {c["center_code"] for c in r.json()["centres"]} == set(CENTRES)
    r = env["client"].get("/social/summary", headers=env["be"])
    assert r.json()["head_office"] is False
    assert [c["center_code"] for c in r.json()["centres"]] == ["BE01"]


def test_only_head_office_drafts_posts(env):
    r = env["client"].post(
        "/social/posts",
        json={"center_code": "BE01", "brand": "RoboThink", "scheduled_local": "2027-01-21T18:30"},
        headers=env["be"],
    )
    assert r.status_code == 403


# -- uploads and consent ---------------------------------------------------


def test_child_without_consent_is_held(env):
    up = upload(env, shows_children=True, consent=False)
    assert up["status"] == sm.HELD
    up2 = upload(env, shows_children=True, consent=True)
    assert up2["status"] == sm.RECEIVED
    up3 = upload(env, shows_children=False)
    assert up3["status"] == sm.RECEIVED


def test_held_upload_cannot_go_in_a_post(env):
    held = upload(env, shows_children=True, consent=False)
    r = env["client"].post(
        "/social/posts",
        json={
            "center_code": "BE01",
            "brand": "RoboThink",
            "scheduled_local": "2027-01-21T18:30",
            "upload_ids": [held["id"]],
        },
        headers=env["ho"],
    )
    assert r.status_code == 422


def test_file_type_and_size_limits(env):
    c = env["client"]
    bad = {"brand": "RoboThink", "content_type": "application/pdf", "size_bytes": 10}
    assert c.post("/social/uploads/start", json=bad, headers=env["be"]).status_code == 422
    big = {"brand": "RoboThink", "content_type": "video/mp4", "size_bytes": sm.MAX_VIDEO_BYTES + 1}
    assert c.post("/social/uploads/start", json=big, headers=env["be"]).status_code == 422
    nobrand = {"brand": "Other", "content_type": "image/jpeg", "size_bytes": 10}
    assert c.post("/social/uploads/start", json=nobrand, headers=env["be"]).status_code == 422


def test_finish_fails_if_file_never_arrived(env):
    c = env["client"]
    r = c.post(
        "/social/uploads/start",
        json={"brand": "RoboThink", "content_type": "image/jpeg", "size_bytes": 10},
        headers=env["be"],
    )
    r = c.post(f"/social/uploads/{r.json()['upload_id']}/finish", headers=env["be"])
    assert r.status_code == 409


def test_weekly_allowance(env, monkeypatch):
    monkeypatch.setattr(sm, "MAX_CENTRE_BYTES_PER_CYCLE", 1500)
    upload(env, size=1000)
    r = env["client"].post(
        "/social/uploads/start",
        json={"brand": "RoboThink", "content_type": "image/jpeg", "size_bytes": 1000},
        headers=env["be"],
    )
    assert r.status_code == 413


def test_view_links_only_for_ready_files(env):
    up = upload(env)
    assert up["view_url"].startswith("https://bucket.test/get/BE01/")


# -- deadlines in each centre's own time zone ------------------------------


def test_cycle_uses_centre_time_zone():
    # Uploads are due Saturday 8 pm at the centre.
    # Sat 16 Jan 2027 09:30 UTC = 8:30 pm in Melbourne (past the deadline)
    # but only 3:30 am Saturday in Chicago.
    moment = datetime(2027, 1, 16, 9, 30)
    assert sm.cycle_for(moment, "Australia/Melbourne") == date(2027, 1, 18)
    assert sm.cycle_for(moment, "America/Chicago") == date(2027, 1, 11)
    # 7:59 pm Saturday in Melbourne is still this week
    assert sm.cycle_for(datetime(2027, 1, 16, 8, 59), "Australia/Melbourne") == date(2027, 1, 11)
    # Sunday belongs to the next week's cycle
    assert sm.cycle_for(datetime(2027, 1, 16, 14, 0), "Australia/Melbourne") == date(2027, 1, 18)


def test_summary_shows_local_deadline(env):
    r = env["client"].get("/social/summary", headers=env["be"]).json()
    assert r["time_zone"] == "Australia/Melbourne"
    assert r["cycle_week"] == "2027-01-11"
    assert r["upload_deadline_local"] == "2027-01-16 20:00"


def test_post_time_is_stored_in_centre_time(env):
    r = env["client"].post(
        "/social/posts",
        json={"center_code": "DAL01", "brand": "RoboThink", "scheduled_local": "2027-01-21T18:30"},
        headers=env["ho"],
    )
    assert r.status_code == 200, r.text
    assert r.json()["time_zone"] == "America/Chicago"
    with env["Session"]() as db:
        post = db.query(sm.SocialPost).first()
        assert post.scheduled_utc == datetime(2027, 1, 22, 0, 30)
        assert post.week_start == date(2027, 1, 18)


# -- approvals and the media register --------------------------------------


def make_post(env, upload_ids, center="BE01", brand="RoboThink"):
    r = env["client"].post(
        "/social/posts",
        json={
            "center_code": center,
            "brand": brand,
            "format": "reel",
            "caption": "Robotics comp day!",
            "scheduled_local": "2027-01-21T18:30",
            "upload_ids": upload_ids,
        },
        headers=env["ho"],
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_full_week_flow(env):
    c = env["client"]
    up = upload(env)
    post = make_post(env, [up["id"]])
    assert post["status"] == sm.DRAFT

    r = c.get("/social/posts", headers=env["be"]).json()["posts"]
    assert [p["id"] for p in r] == [post["id"]]

    r = c.post(f"/social/posts/{post['id']}/review", json={"action": "request_changes"}, headers=env["be"])
    assert r.status_code == 422  # needs a comment
    r = c.post(
        f"/social/posts/{post['id']}/review",
        json={"action": "request_changes", "comment": "It was Saturday, not Friday"},
        headers=env["be"],
    )
    assert r.json()["status"] == sm.CHANGES_REQUESTED

    r = c.patch(f"/social/posts/{post['id']}", json={"caption": "Saturday comp!"}, headers=env["ho"])
    assert r.json()["status"] == sm.DRAFT
    r = c.post(f"/social/posts/{post['id']}/review", json={"action": "confirm"}, headers=env["be"])
    assert r.json()["status"] == sm.CENTRE_CONFIRMED

    assert c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["be"]).status_code == 403
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["ho"])
    assert r.json()["status"] == sm.APPROVED
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "mark_scheduled"}, headers=env["ho"])
    assert r.json()["status"] == sm.SCHEDULED

    with env["Session"]() as db:
        uses = db.query(sm.SocialMediaUse).all()
        assert sorted(u.platform for u in uses) == ["facebook", "instagram"]
        assert db.get(sm.SocialUpload, up["id"]).status == sm.USED


def test_no_repeat_on_same_page_and_platform(env):
    c = env["client"]
    up = upload(env)
    first = make_post(env, [up["id"]])
    c.post(f"/social/posts/{first['id']}/decide", json={"action": "approve"}, headers=env["ho"])
    c.post(f"/social/posts/{first['id']}/decide", json={"action": "mark_scheduled"}, headers=env["ho"])

    again = make_post(env, [up["id"]])
    r = c.post(f"/social/posts/{again['id']}/decide", json={"action": "approve"}, headers=env["ho"])
    assert r.status_code == 409

    # The other brand's Page at the same centre may use it.
    other_brand = make_post(env, [up["id"]], brand="Gem Kids Academy")
    r = c.post(f"/social/posts/{other_brand['id']}/decide", json={"action": "approve"}, headers=env["ho"])
    assert r.status_code == 200


def test_only_approved_posts_can_be_scheduled(env):
    post = make_post(env, [upload(env)["id"]])
    r = env["client"].post(f"/social/posts/{post['id']}/decide", json={"action": "mark_scheduled"}, headers=env["ho"])
    assert r.status_code == 409


# -- deleting and taking down ----------------------------------------------


def test_centre_deletes_unused_upload(env):
    up = upload(env)
    r = env["client"].delete(f"/social/uploads/{up['id']}", headers=env["be"])
    assert r.json()["removed"] is True
    assert env["storage"].deleted


def test_used_file_needs_head_office_takedown(env):
    c = env["client"]
    up = upload(env)
    post = make_post(env, [up["id"]])
    c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["ho"])
    c.post(f"/social/posts/{post['id']}/decide", json={"action": "mark_scheduled"}, headers=env["ho"])
    assert c.delete(f"/social/uploads/{up['id']}", headers=env["be"]).status_code == 403

    pending = make_post(env, [up["id"]], brand="Gem Kids Academy")
    r = c.delete(f"/social/uploads/{up['id']}", headers=env["ho"])
    assert r.status_code == 200
    assert pending["id"] in r.json()["posts_returned_to_draft"]


def test_old_unused_files_removed(env):
    up = upload(env)
    env["clock"]["now"] = datetime(2027, 5, 1)
    r = env["client"].post("/social/maintenance/remove-old-unused", headers=env["ho"])
    assert r.json()["removed"] == 1
    with env["Session"]() as db:
        assert db.get(sm.SocialUpload, up["id"]).status == sm.REMOVED


def test_bucket_links_are_signed_and_short_lived():
    storage = sm.BucketStorage(
        "https://storage.example.test", "social-bucket", "AKIDEXAMPLE", "secret", origins=[]
    )
    put = storage.upload_link("BE01/2027-01-11/abc.jpg", "image/jpeg")
    get = storage.view_link("BE01/2027-01-11/abc.jpg")
    for url in (put, get):
        assert "X-Amz-Signature=" in url
        assert f"X-Amz-Expires={sm.LINK_TTL_SECONDS}" in url
        assert "BE01/2027-01-11/abc.jpg" in url


def test_storage_off_until_all_variables_set(monkeypatch):
    for name in ("ENDPOINT", "NAME", "ACCESS_KEY", "SECRET_KEY"):
        monkeypatch.delenv(f"SOCIAL_BUCKET_{name}", raising=False)
    assert sm.storage_from_env() is None


# -- Meta connection check ---------------------------------------------------


def fake_graph(responses):
    def get(path, params):
        assert params["access_token"] == "secret-token"
        if isinstance(responses.get(path), Exception):
            raise responses[path]
        return responses[path]

    return get


def test_meta_status_lists_pages_without_the_token():
    graph = fake_graph(
        {
            "me": {"id": "1", "name": "gem-ai-poster"},
            "me/permissions": {
                "data": [{"permission": p, "status": "granted"} for p in sm.NEEDED_PERMISSIONS[:-1]]
                + [{"permission": "instagram_manage_insights", "status": "declined"}]
            },
            "me/accounts": {
                "data": [
                    {"id": "10", "name": "Gem Kids Academy Rouse Hill", "instagram_business_account": {"id": "9", "username": "gemkids_rh"}},
                    {"id": "11", "name": "Gem Kids Academy Marsden Park"},
                ]
            },
        }
    )
    status = sm.meta_status("secret-token", graph)
    assert status["connected"] is True
    assert status["missing_permissions"] == ["instagram_manage_insights"]
    assert status["pages"][0]["instagram"] == "gemkids_rh"
    assert status["pages"][1]["instagram"] is None
    assert "secret-token" not in str(status)


def test_meta_status_without_token_or_when_refused():
    assert sm.meta_status(None)["connected"] is False
    graph = fake_graph({"me": RuntimeError("Invalid OAuth access token")})
    status = sm.meta_status("secret-token", graph)
    assert status["connected"] is False
    assert "Invalid OAuth" in status["problem"]


def test_meta_status_is_head_office_only(env):
    assert env["client"].get("/social/meta/status", headers=env["be"]).status_code == 403
    r = env["client"].get("/social/meta/status", headers=env["ho"])
    assert r.status_code == 200
