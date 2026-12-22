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


CHILD_NAMES = {"BE01": ["Ava Thompson", "Li Wei"]}


class FakeStorage(sm.Storage):
    def __init__(self):
        self.files = {}
        self.deleted = []
        self.contents = {}

    def upload_link(self, key, content_type):
        return f"https://bucket.test/put/{key}"

    def view_link(self, key, ttl=900):
        return f"https://bucket.test/get/{key}"

    def size_of(self, key):
        return self.files.get(key)

    def delete(self, key):
        self.deleted.append(key)
        self.files.pop(key, None)

    def read_chunks(self, key):
        return [self.contents.get(key, b"file-bytes")]

    def write(self, key, fileobj, content_type):
        data = fileobj.read()
        self.files[key] = len(data)
        self.contents[key] = data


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
            child_names_for_centre=lambda db, code: CHILD_NAMES.get(code, []),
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


def attach_asset(env, post_id, content_type="image/jpeg", size=2000):
    c = env["client"]
    r = c.post(f"/social/posts/{post_id}/asset/start", json={"content_type": content_type}, headers=env["ho"])
    assert r.status_code == 200, r.text
    key = r.json()["key"]
    env["storage"].files[key] = size
    r = c.post(f"/social/posts/{post_id}/asset/finish", json={"key": key, "content_type": content_type}, headers=env["ho"])
    assert r.status_code == 200, r.text
    return r.json()


def make_post(env, upload_ids, center="BE01", brand="RoboThink", caption="Robotics comp day!",
              when="2027-01-21T18:30", asset=True, platforms=None):
    body = {
        "center_code": center,
        "brand": brand,
        "format": "reel",
        "caption": caption,
        "scheduled_local": when,
        "upload_ids": upload_ids,
    }
    if platforms:
        body["platforms"] = platforms
    r = env["client"].post("/social/posts", json=body, headers=env["ho"])
    assert r.status_code == 200, r.text
    post = r.json()
    if asset:
        post = attach_asset(env, post["id"])
    return post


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

    assert c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["rh"]).status_code == 404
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


# -- content rules (head office, Dec 2026) ---------------------------------


def approve(env, post_id, **extra):
    return env["client"].post(
        f"/social/posts/{post_id}/decide", json={"action": "approve", **extra}, headers=env["ho"]
    )


def test_post_needs_finished_asset_before_approval(env):
    post = make_post(env, [upload(env)["id"]], asset=False)
    r = approve(env, post["id"])
    assert r.status_code == 422
    assert "finished image" in r.json()["detail"]["message"]
    done = attach_asset(env, post["id"])
    assert done["has_asset"] is True
    assert done["asset_url"].startswith("https://bucket.test/get/social/BE01/posts/")
    assert approve(env, post["id"]).status_code == 200


def test_centre_cannot_upload_finished_asset(env):
    post = make_post(env, [upload(env)["id"]], asset=False)
    r = env["client"].post(f"/social/posts/{post['id']}/asset/start", json={"content_type": "image/jpeg"}, headers=env["be"])
    assert r.status_code == 403


def test_new_asset_needs_new_approval_and_old_file_removed(env):
    post = make_post(env, [upload(env)["id"]])
    first_key = None
    with env["Session"]() as db:
        first_key = db.get(sm.SocialPost, post["id"]).asset_key
    assert approve(env, post["id"]).json()["status"] == sm.APPROVED
    again = attach_asset(env, post["id"])
    assert again["status"] == sm.CENTRE_CONFIRMED
    assert first_key in env["storage"].deleted


def test_asset_type_and_size_limits(env):
    post = make_post(env, [upload(env)["id"]], asset=False)
    c = env["client"]
    r = c.post(f"/social/posts/{post['id']}/asset/start", json={"content_type": "application/pdf"}, headers=env["ho"])
    assert r.status_code == 422
    r = c.post(f"/social/posts/{post['id']}/asset/start", json={"content_type": "image/png"}, headers=env["ho"])
    key = r.json()["key"]
    env["storage"].files[key] = sm.MAX_PHOTO_BYTES + 1
    r = c.post(f"/social/posts/{post['id']}/asset/finish", json={"key": key, "content_type": "image/png"}, headers=env["ho"])
    assert r.status_code == 422
    assert key in env["storage"].deleted


def test_gem_post_uses_gem_contact_link(env, monkeypatch):
    monkeypatch.setenv("SOCIAL_ROBOTHINK_LINK", "https://robothink.com.au/free-trial")
    ok = make_post(env, [upload(env, brand="Gem Kids Academy")["id"]], brand="Gem Kids Academy",
                   caption="Book a chat: https://gemkidsacademy.com.au/contact")
    assert approve(env, ok["id"]).status_code == 200
    wrong = make_post(env, [upload(env, brand="Gem Kids Academy")["id"]], brand="Gem Kids Academy",
                      caption="Try robotics at robothink.com.au/free-trial")
    r = approve(env, wrong["id"])
    assert r.status_code == 422
    assert "can only link to https://gemkidsacademy.com.au/contact" in r.json()["detail"]["message"]


def test_robothink_post_uses_trial_link(env, monkeypatch):
    post = make_post(env, [upload(env)["id"]], caption="Free trial: https://robothink.com.au/free-trial")
    r = approve(env, post["id"])
    assert r.status_code == 422  # link not set up yet
    assert "isn't set up" in r.json()["detail"]["message"]
    monkeypatch.setenv("SOCIAL_ROBOTHINK_LINK", "https://robothink.com.au/free-trial")
    assert approve(env, post["id"]).status_code == 200
    gem_link = make_post(env, [upload(env)["id"]], caption="See www.gemkidsacademy.com.au/contact")
    assert approve(env, gem_link["id"]).status_code == 422


def test_monthly_caption_link_limit_per_page(env, monkeypatch):
    monkeypatch.setenv("SOCIAL_MONTHLY_LINK_LIMIT", "2")
    link = "Enrol: https://gemkidsacademy.com.au/contact"
    gem = "Gem Kids Academy"
    for day in ("2027-01-05T18:30", "2027-01-12T18:30"):
        p = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, caption=link, when=day)
        assert approve(env, p["id"]).status_code == 200
    third = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, caption=link, when="2027-01-19T18:30")
    r = approve(env, third["id"])
    assert r.status_code == 422
    assert "put it in the image" in r.json()["detail"]["message"]
    # Without the link it goes through.
    env["client"].patch(f"/social/posts/{third['id']}", json={"caption": "Enrol now, link in our bio"}, headers=env["ho"])
    assert approve(env, third["id"]).status_code == 200
    # A new month, another Page (Rouse Hill) and Instagram-only posts are counted separately.
    feb = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, caption=link, when="2027-02-02T18:30")
    assert approve(env, feb["id"]).status_code == 200
    rh = make_post(env, [upload(env, who="rh", brand=gem)["id"]], center="RH01", brand=gem, caption=link)
    assert approve(env, rh["id"]).status_code == 200
    ig = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, caption=link, when="2027-01-26T18:30",
                   platforms=["instagram"])
    assert approve(env, ig["id"]).status_code == 200


def test_caption_naming_a_child_needs_confirmation(env):
    post = make_post(env, [upload(env)["id"]], caption="Well done Ava on building the robot arm!")
    r = approve(env, post["id"])
    assert r.status_code == 422
    assert "Ava" in r.json()["detail"]["message"]
    # Head office checked: it isn't a child's name here (or they accept it).
    assert approve(env, post["id"], confirmed=True).status_code == 200


def test_head_office_and_centre_see_checks(env):
    make_post(env, [upload(env)["id"]], caption="Great work Thompson team", asset=False)
    for who in ("ho", "be"):
        post = env["client"].get("/social/posts", headers=env[who]).json()["posts"][0]
        assert sorted(c["rule"] for c in post["checks"]) == ["child_names", "finished_asset"]


def test_centre_admin_approves_and_skips_own_posts(env):
    c = env["client"]
    post = make_post(env, [upload(env)["id"]])
    # Another centre can't even see it.
    assert c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["rh"]).status_code == 404
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["be"])
    assert r.status_code == 200 and r.json()["status"] == sm.APPROVED
    assert r.json()["approved_by"] == "dhiren"
    # Marking as posted by hand stays with head office.
    assert c.post(f"/social/posts/{post['id']}/decide", json={"action": "mark_scheduled"}, headers=env["be"]).status_code == 403
    other = make_post(env, [upload(env)["id"]])
    assert c.post(f"/social/posts/{other['id']}/decide", json={"action": "skip"}, headers=env["be"]).json()["status"] == sm.SKIPPED


def test_centre_admin_follows_the_same_checks(env):
    c = env["client"]
    post = make_post(env, [upload(env)["id"]], caption="Well done Ava!", asset=False)
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve", "confirmed": True}, headers=env["be"])
    assert r.status_code == 422  # no finished image yet
    attach_asset(env, post["id"])
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["be"])
    assert r.status_code == 422  # may name a child
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve", "confirmed": True}, headers=env["be"])
    assert r.status_code == 200


def test_prices_and_offers_still_need_head_office(env):
    c = env["client"]
    post = make_post(env, [upload(env)["id"]])
    c.patch(f"/social/posts/{post['id']}", json={"needs_head_office": True}, headers=env["ho"])
    r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["be"])
    assert r.status_code == 403 and "head office" in r.json()["detail"]
    assert c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env["ho"]).status_code == 200


def test_caption_checks_unit():
    assert sm.links_in("Visit gemkidsacademy.com.au/contact today.") == ["gemkidsacademy.com.au/contact"]
    assert sm.links_in("No links, just 3.5 hours of fun") == []
    assert sm.host_of("https://www.GemKidsAcademy.com.au/contact") == "gemkidsacademy.com.au"
    assert sm.name_words(["Li Wei", "Ava-Rose O'Neil"]) == {"Wei", "Ava", "Rose", "Neil"}
    # Short names (Li) are skipped to avoid matching ordinary words.
    assert sm.caption_checks("Li and friends", "Gem Kids Academy", 0, ["Li Wei"]) == []


def test_later_columns_added_to_old_table():
    from sqlalchemy import text, inspect
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE social_posts (id INTEGER PRIMARY KEY, caption TEXT)"))
    assert sorted(sm.add_missing_columns(engine)) == sorted(sm.LATER_POST_COLUMNS)
    cols = {c["name"] for c in inspect(engine).get_columns("social_posts")}
    assert set(sm.LATER_POST_COLUMNS) <= cols
    assert sm.add_missing_columns(engine) == []


# -- the Sunday drafting agent's key ---------------------------------------

AGENT_KEY = "k" * 40


@pytest.fixture
def agent(env, monkeypatch):
    monkeypatch.setenv("SOCIAL_AGENT_KEY", AGENT_KEY)
    return {"X-Social-Agent-Key": AGENT_KEY}


def test_agent_key_must_match_and_be_long(env, monkeypatch):
    c = env["client"]
    assert c.get("/social/posts", headers={"X-Social-Agent-Key": AGENT_KEY}).status_code == 401  # not set
    monkeypatch.setenv("SOCIAL_AGENT_KEY", "short")
    assert c.get("/social/posts", headers={"X-Social-Agent-Key": "short"}).status_code == 401
    monkeypatch.setenv("SOCIAL_AGENT_KEY", AGENT_KEY)
    assert c.get("/social/posts", headers={"X-Social-Agent-Key": "x" * 40}).status_code == 401
    assert c.get("/social/posts", headers={"X-Social-Agent-Key": AGENT_KEY}).status_code == 200


def test_agent_drafts_posts_for_any_centre(env, agent):
    c = env["client"]
    up = upload(env)
    assert c.get("/social/uploads?center_code=BE01", headers=agent).json()["uploads"][0]["id"] == up["id"]
    r = c.get(f"/social/uploads/{up['id']}/file", headers=agent)
    assert r.status_code == 200 and r.content == b"file-bytes"
    r = c.post(
        "/social/posts",
        json={"center_code": "BE01", "brand": "RoboThink", "caption": "Comp day", "scheduled_local": "2027-01-21T18:30",
              "upload_ids": [up["id"]]},
        headers=agent,
    )
    assert r.status_code == 200, r.text
    post = r.json()
    r = c.post(
        f"/social/posts/{post['id']}/asset/file",
        files={"file": ("post.png", b"\x89PNG-finished", "image/png")},
        data={"content_type": "image/png"},
        headers=agent,
    )
    assert r.status_code == 200, r.text
    assert r.json()["has_asset"] is True
    assert [ch["rule"] for ch in r.json()["checks"]] == []
    with env["Session"]() as db:
        saved = db.get(sm.SocialPost, post["id"])
        assert saved.created_by == sm.AGENT_NAME
        assert env["storage"].contents[saved.asset_key] == b"\x89PNG-finished"
    r = c.patch(f"/social/posts/{post['id']}", json={"caption": "Comp day, Saturday"}, headers=agent)
    assert r.status_code == 200


def test_agent_cannot_approve_delete_or_confirm(env, agent):
    c = env["client"]
    up = upload(env)
    post = make_post(env, [up["id"]])
    for action in ("approve", "skip", "mark_scheduled"):
        assert c.post(f"/social/posts/{post['id']}/decide", json={"action": action}, headers=agent).status_code == 403
    assert c.post(f"/social/posts/{post['id']}/review", json={"action": "confirm"}, headers=agent).status_code == 403
    assert c.delete(f"/social/uploads/{up['id']}", headers=agent).status_code == 403
    assert c.post("/social/maintenance/remove-old-unused", headers=agent).status_code == 403


def test_agent_only_changes_drafts(env, agent):
    c = env["client"]
    post = make_post(env, [upload(env)["id"]])
    c.post(f"/social/posts/{post['id']}/review", json={"action": "confirm"}, headers=env["be"])
    r = c.patch(f"/social/posts/{post['id']}", json={"caption": "sneaky"}, headers=agent)
    assert r.status_code == 403
    r = c.post(f"/social/posts/{post['id']}/asset/start", json={"content_type": "image/png"}, headers=agent)
    assert r.status_code == 403
    # After the centre asks for changes, the agent may rework it.
    c.post(f"/social/posts/{post['id']}/review", json={"action": "request_changes", "comment": "Wrong day"}, headers=env["be"])
    assert c.patch(f"/social/posts/{post['id']}", json={"caption": "Right day"}, headers=agent).status_code == 200


def test_centres_cannot_use_agent_file_routes(env):
    c = env["client"]
    up = upload(env)
    assert c.get(f"/social/uploads/{up['id']}/file", headers=env["be"]).status_code == 403
    post = make_post(env, [up["id"]], asset=False)
    r = c.post(f"/social/posts/{post['id']}/asset/file", files={"file": ("a.png", b"x", "image/png")},
               data={"content_type": "image/png"}, headers=env["be"])
    assert r.status_code == 403


def test_held_upload_file_not_served(env, agent):
    held = upload(env, shows_children=True, consent=False)
    assert env["client"].get(f"/social/uploads/{held['id']}/file", headers=agent).status_code == 409


# -- publishing approved posts to Facebook and Instagram -------------------


class FakeGraph:
    PAGES = [
        {"id": "P-BE", "name": "Gem Kids Academy Bentleigh East", "access_token": "pt-be",
         "instagram_business_account": {"id": "IG-BE"}},
        {"id": "P-RH", "name": "Gem Kids Academy Rouse Hill", "access_token": "pt-rh",
         "instagram_business_account": {"id": "IG-RH"}},
        {"id": "P-RBE", "name": "RoboThink Bentleigh East", "access_token": "pt-rbe"},
    ]

    def __init__(self, fail=None):
        self.posts = []
        self.fail = fail or set()

    def get(self, path, params):
        if path == "me/accounts":
            return {"data": self.PAGES}
        return {"status_code": "FINISHED"}

    def post(self, path, params):
        self.posts.append((path, dict(params)))
        if any(f in path for f in self.fail):
            raise RuntimeError("Meta said no")
        if path.endswith("/media"):
            return {"id": "container-1"}
        if path.endswith("/photos"):
            return {"id": "photo-1", "post_id": "P_post-1"}
        return {"id": "ig-media-1"}


NAMES = {"BE01": "Bentleigh East", "RH01": "Rouse hill"}


def approved_post(env, **kw):
    post = make_post(env, [upload(env, brand=kw.get("brand", "Gem Kids Academy"))["id"]], **kw)
    assert approve(env, post["id"]).status_code == 200
    return post


def run(env, graph, at):
    with env["Session"]() as db:
        return sm.publish_due(db, env["storage"], sm.MetaPublisher("tok", graph.get, graph.post, sleep=lambda s: None), at, NAMES)


def test_page_for_matches_brand_and_suburb_only():
    pages = FakeGraph.PAGES
    assert sm.page_for(pages, "Gem Kids Academy", "Rouse hill")["id"] == "P-RH"
    assert sm.page_for(pages, "RoboThink", "Bentleigh East")["id"] == "P-RBE"
    assert sm.page_for(pages, "RoboThink", "Rouse hill") is None
    assert sm.page_for(pages, "Gem Kids Academy", "") is None


def test_instagram_caption_moves_link_to_bio():
    text = sm.instagram_caption("Book a free assessment: https://gemkidsacademy.com.au/contact or call 1300 515 664.")
    assert "http" not in text and "gemkidsacademy.com.au" not in text
    assert text.endswith("Link in our bio.")
    assert sm.instagram_caption("No link here") == "No link here"


def test_publishes_only_when_due_and_approved(env):
    graph = FakeGraph()
    gem = "Gem Kids Academy"
    post = approved_post(env, brand=gem, caption="Enrol: https://gemkidsacademy.com.au/contact", when="2027-01-21T18:30")
    draft = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-21T18:30")
    # 18:29 in Melbourne (UTC+11) is 07:29 UTC: not yet.
    assert run(env, graph, datetime(2027, 1, 21, 7, 29)) == []
    results = run(env, graph, datetime(2027, 1, 21, 7, 31))
    assert [r["post_id"] for r in results] == [post["id"]]
    assert results[0]["status"] == sm.PUBLISHED
    paths = [p for p, _ in graph.posts]
    assert paths == ["P-BE/photos", "IG-BE/media", "IG-BE/media_publish"]
    fb, ig = graph.posts[0][1], graph.posts[1][1]
    assert "https://gemkidsacademy.com.au/contact" in fb["caption"] and fb["access_token"] == "pt-be"
    assert "http" not in ig["caption"] and ig["image_url"].startswith("https://bucket.test/get/")
    with env["Session"]() as db:
        assert db.get(sm.SocialPost, draft["id"]).status == sm.DRAFT
        assert sorted(u.platform for u in db.query(sm.SocialMediaUse).filter_by(post_id=post["id"])) == ["facebook", "instagram"]
    # Running again publishes nothing twice.
    assert run(env, graph, datetime(2027, 1, 22, 0, 0)) == []
    assert len(graph.posts) == 3


def test_failed_platform_is_retried_without_double_posting(env):
    gem = "Gem Kids Academy"
    post = approved_post(env, brand=gem)
    results = run(env, FakeGraph(fail={"IG-BE/media"}), datetime(2027, 1, 22, 0, 0))
    assert results[0]["status"] == sm.PUBLISH_FAILED and "instagram" in results[0]["error"]
    listed = env["client"].get("/social/posts", headers=env["ho"]).json()["posts"][0]
    assert listed["status"] == sm.PUBLISH_FAILED and "Meta said no" in listed["publish_error"]
    # Head office approves again to retry: only Instagram is sent this time.
    assert approve(env, post["id"]).status_code == 200
    graph = FakeGraph()
    assert run(env, graph, datetime(2027, 1, 22, 0, 10))[0]["status"] == sm.PUBLISHED
    assert [p for p, _ in graph.posts] == ["IG-BE/media", "IG-BE/media_publish"]


def test_no_matching_page_fails_safely(env):
    post = approved_post(env, brand="RoboThink", center="BE01")
    graph = FakeGraph()
    graph.PAGES = [p for p in FakeGraph.PAGES if p["id"] != "P-RBE"]
    results = run(env, graph, datetime(2027, 1, 22, 0, 0))
    assert results[0]["status"] == sm.PUBLISH_FAILED and "No single RoboThink Page" in results[0]["error"]
    assert graph.posts == []


def test_published_post_is_locked(env):
    post = approved_post(env, brand="Gem Kids Academy")
    run(env, FakeGraph(), datetime(2027, 1, 22, 0, 0))
    c = env["client"]
    assert c.patch(f"/social/posts/{post['id']}", json={"caption": "x"}, headers=env["ho"]).status_code == 409
    assert c.post(f"/social/posts/{post['id']}/decide", json={"action": "skip"}, headers=env["ho"]).status_code == 409


def test_publish_switch_and_job(env, monkeypatch):
    monkeypatch.delenv("SOCIAL_AUTO_PUBLISH", raising=False)
    assert sm.run_publish_job(env["Session"]) == []
    r = env["client"].post("/social/maintenance/publish-due", headers=env["ho"])
    assert r.status_code == 409
    monkeypatch.setenv("SOCIAL_AUTO_PUBLISH", "on")
    monkeypatch.delenv("META_SYSTEM_USER_TOKEN", raising=False)
    assert sm.run_publish_job(env["Session"], storage_factory=lambda: env["storage"]) == []
    assert env["client"].post("/social/maintenance/publish-due", headers=env["be"]).status_code == 403


def test_ninety_day_rule_covers_everything(env):
    c = env["client"]
    old_unused = upload(env)
    used = upload(env)
    published = make_post(env, [used["id"]])
    approve(env, published["id"])
    c.post(f"/social/posts/{published['id']}/decide", json={"action": "mark_scheduled"}, headers=env["ho"])
    spare = make_post(env, [upload(env)["id"]])
    c.post(f"/social/posts/{spare['id']}/plan", json={"reserve": True}, headers=env["be"])
    with env["Session"]() as db:
        published_asset = db.get(sm.SocialPost, published["id"]).asset_key
        spare_asset = db.get(sm.SocialPost, spare["id"]).asset_key
    # 89 days later nothing goes.
    soon = datetime(2027, 4, 9, 0, 0)
    assert sm.run_purge_job(env["Session"], storage_factory=lambda: env["storage"], now=lambda: soon)["removed"] == 0
    later = datetime(2027, 4, 20, 0, 0)  # more than 90 days after everything above
    result = sm.run_purge_job(env["Session"], storage_factory=lambda: env["storage"], now=lambda: later)
    assert result == {"removed": 3, "posts_skipped": 1, "finished_files_removed": 2}
    with env["Session"]() as db:
        assert db.get(sm.SocialUpload, old_unused["id"]).status == sm.REMOVED
        assert db.get(sm.SocialUpload, used["id"]).status == sm.REMOVED
        p = db.get(sm.SocialPost, published["id"])
        assert p.status == sm.SCHEDULED and p.asset_key is None and p.caption  # record kept
        assert db.get(sm.SocialPost, spare["id"]).status == sm.SKIPPED
        assert db.query(sm.SocialMediaUse).filter_by(upload_id=used["id"]).count() == 2  # register kept
    assert published_asset in env["storage"].deleted and spare_asset in env["storage"].deleted
    assert sm.run_purge_job(env["Session"], storage_factory=lambda: None)["removed"] == 0


def test_spare_posts_wait_and_can_be_swapped_in(env):
    c = env["client"]
    gem = "Gem Kids Academy"
    week = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-19T18:30")
    spare = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-26T18:30")
    r = c.post(f"/social/posts/{spare['id']}/plan", json={"reserve": True}, headers=env["be"])
    assert r.json()["reserve"] is True
    # Spares are listed with their flag; another centre can't touch them.
    assert c.post(f"/social/posts/{spare['id']}/plan", json={"reserve": False}, headers=env["rh"]).status_code == 404
    # An approved spare never publishes.
    approve(env, spare["id"])
    assert run(env, FakeGraph(), datetime(2027, 2, 1, 0, 0)) == []
    # The centre swaps the spare into this week.
    approve(env, week["id"])
    r = c.post(f"/social/posts/{spare['id']}/swap", json={"with": week["id"]}, headers=env["be"])
    assert r.status_code == 200
    by_id = {p["id"]: p for p in r.json()["posts"]}
    assert by_id[spare["id"]]["reserve"] is False and by_id[spare["id"]]["scheduled_local"] == "2027-01-19T18:30"
    assert by_id[week["id"]]["reserve"] is True and by_id[week["id"]]["scheduled_local"] == "2027-01-26T18:30"
    assert by_id[spare["id"]]["status"] == sm.APPROVED  # approval kept
    results = run(env, FakeGraph(), datetime(2027, 1, 20, 0, 0))
    assert [x["post_id"] for x in results] == [spare["id"]]


def test_agent_can_plan_but_not_swap(env, agent):
    c = env["client"]
    post = make_post(env, [upload(env)["id"]])
    other = make_post(env, [upload(env)["id"]])
    assert c.post(f"/social/posts/{post['id']}/plan", json={"reserve": True, "scheduled_local": "2027-02-02T18:30"}, headers=agent).status_code == 200
    assert c.post(f"/social/posts/{post['id']}/swap", json={"with": other["id"]}, headers=agent).status_code == 403
    r = c.post("/social/posts", json={"center_code": "BE01", "brand": "RoboThink", "caption": "Spare", "scheduled_local": "2027-01-28T18:30", "reserve": True}, headers=agent)
    assert r.json()["reserve"] is True


def test_no_approval_while_changes_are_asked_for(env):
    c = env["client"]
    post = make_post(env, [upload(env)["id"]])
    r = c.post(f"/social/posts/{post['id']}/review", json={"action": "request_changes", "comment": "Wrong date"}, headers=env["ho"])
    assert r.json()["status"] == sm.CHANGES_REQUESTED
    for who in ("ho", "be"):
        r = c.post(f"/social/posts/{post['id']}/decide", json={"action": "approve"}, headers=env[who])
        assert r.status_code == 409 and "reworked" in r.json()["detail"]
    # Once the post is reworked it can be approved again.
    r = c.patch(f"/social/posts/{post['id']}", json={"caption": "Robotics comp day on Saturday!"}, headers=env["ho"])
    assert r.json()["status"] == sm.DRAFT
    assert approve(env, post["id"]).status_code == 200


def test_late_approval_moves_to_next_free_evening(env):
    gem = "Gem Kids Academy"
    late = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-18T18:30")
    make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-19T18:30")
    # A RoboThink post the same evening doesn't block a Gem post.
    make_post(env, [upload(env)["id"]], when="2027-01-20T18:30")
    env["clock"]["now"] = datetime(2027, 1, 19, 3, 0)  # Tue 19 Jan, 2 pm in Melbourne
    r = approve(env, late["id"])
    assert r.status_code == 200, r.text
    assert r.json()["scheduled_local"] == "2027-01-20T18:30"
    assert r.json()["rescheduled_from"] == "2027-01-18T18:30"
    # Not sent straight away; it goes out at the new time.
    assert run(env, FakeGraph(), datetime(2027, 1, 19, 4, 0)) == []
    assert [x["post_id"] for x in run(env, FakeGraph(), datetime(2027, 1, 20, 8, 0))] == [late["id"]]


def test_approval_in_time_keeps_its_slot(env):
    post = make_post(env, [upload(env)["id"]], when="2027-01-21T18:30")
    r = approve(env, post["id"])
    assert r.json()["scheduled_local"] == "2027-01-21T18:30" and "rescheduled_from" not in r.json()


def attach_bytes(env, post_id, data):
    c = env["client"]
    r = c.post(f"/social/posts/{post_id}/asset/start", json={"content_type": "image/jpeg"}, headers=env["ho"])
    key = r.json()["key"]
    env["storage"].files[key] = len(data)
    env["storage"].contents[key] = data
    r = c.post(f"/social/posts/{post_id}/asset/finish", json={"key": key, "content_type": "image/jpeg"}, headers=env["ho"])
    assert r.status_code == 200, r.text
    return r.json()


def test_two_images_cut_from_one_upload_need_a_tick_not_a_block(env):
    c = env["client"]
    up = upload(env)
    first = make_post(env, [up["id"]], when="2027-01-19T18:30", asset=False)
    second = make_post(env, [up["id"]], when="2027-01-20T18:30", asset=False)
    attach_bytes(env, first["id"], b"top half")
    attach_bytes(env, second["id"], b"bottom half")
    # Both show the tick-box while drafts.
    posts = {p["id"]: p for p in c.get("/social/posts?center_code=BE01", headers=env["ho"]).json()["posts"]}
    assert "repeat_upload" in [x["rule"] for x in posts[second["id"]]["checks"]]
    assert approve(env, first["id"], confirmed=True).status_code == 200
    # The first goes out; the second can still be approved once confirmed.
    run(env, FakeGraph(), datetime(2027, 1, 19, 8, 0))
    r = approve(env, second["id"])
    assert r.status_code == 422 and "different parts" in r.text
    assert approve(env, second["id"], confirmed=True).status_code == 200


def test_same_finished_image_is_still_blocked(env):
    up1, up2 = upload(env), upload(env)
    first = make_post(env, [up1["id"]], when="2027-01-19T18:30", asset=False)
    second = make_post(env, [up2["id"]], when="2027-01-20T18:30", asset=False)
    attach_bytes(env, first["id"], b"same picture")
    attach_bytes(env, second["id"], b"same picture")
    approve(env, first["id"])
    run(env, FakeGraph(), datetime(2027, 1, 19, 8, 0))
    r = approve(env, second["id"], confirmed=True)
    assert r.status_code == 409 and "already posted" in r.json()["detail"]


def test_fingerprint_unit():
    s = FakeStorage()
    s.contents["k"] = b"abc"
    assert sm.fingerprint(s, "k") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    class Broken(FakeStorage):
        def read_chunks(self, key):
            raise OSError("gone")

    assert sm.fingerprint(Broken(), "k") is None


def test_centre_picks_a_special_day(env):
    c = env["client"]
    gem = "Gem Kids Academy"
    post = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-19T18:30")
    other = make_post(env, [upload(env, brand=gem)["id"]], brand=gem, when="2027-01-26T18:30")
    approve(env, post["id"])
    # The centre moves it to a special day and time; approval stays.
    r = c.post(f"/social/posts/{post['id']}/plan", json={"scheduled_local": "2027-01-26T09:00"}, headers=env["be"])
    assert r.status_code == 200, r.text
    assert r.json()["scheduled_local"] == "2027-01-26T09:00" and r.json()["status"] == sm.APPROVED
    assert [x["id"] for x in r.json()["same_day"]] == [other["id"]]
    # It goes out on that day, not before.
    assert run(env, FakeGraph(), datetime(2027, 1, 19, 8, 0)) == []
    assert [x["post_id"] for x in run(env, FakeGraph(), datetime(2027, 1, 25, 22, 30))] == [post["id"]]


def test_cannot_pick_a_time_already_past(env):
    post = make_post(env, [upload(env)["id"]])
    r = env["client"].post(f"/social/posts/{post['id']}/plan", json={"scheduled_local": "2027-01-10T18:30"}, headers=env["be"])
    assert r.status_code == 422 and "still ahead" in r.json()["detail"]


def test_picked_day_must_come_before_the_90_day_clean_up(env):
    post = make_post(env, [upload(env)["id"]])  # drafted Mon 11 Jan 2027
    c = env["client"]
    r = c.post(f"/social/posts/{post['id']}/plan", json={"scheduled_local": "2027-04-20T18:30"}, headers=env["be"])
    assert r.status_code == 422 and "Pick a day up to Sun 4 Apr 2027" in r.json()["detail"]
    r = c.post(f"/social/posts/{post['id']}/plan", json={"scheduled_local": "2027-04-04T09:00"}, headers=env["be"])
    assert r.status_code == 200, r.text


def skip(env, post_id, who="be", **extra):
    return env["client"].post(f"/social/posts/{post_id}/decide", json={"action": "skip", **extra}, headers=env[who])


def upload_status(env, upload_id):
    with env["Session"]() as db:
        return db.get(sm.SocialUpload, upload_id).status


def test_skip_can_remove_the_upload_from_the_pool(env):
    up = upload(env)
    post = make_post(env, [up["id"]])
    r = skip(env, post["id"], remove_uploads=True)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == sm.SKIPPED and r.json()["uploads_removed"] == [up["id"]]
    assert upload_status(env, up["id"]) == sm.REMOVED
    assert any(k.endswith(".jpg") or "uploads" in k for k in env["storage"].deleted)


def test_skip_without_the_tick_keeps_the_upload(env):
    up = upload(env)
    post = make_post(env, [up["id"]])
    r = skip(env, post["id"])
    assert "uploads_removed" not in r.json()
    assert upload_status(env, up["id"]) == sm.RECEIVED


def test_skip_keeps_an_upload_another_post_still_uses(env):
    up = upload(env)
    first = make_post(env, [up["id"]], when="2027-01-19T18:30")
    make_post(env, [up["id"]], when="2027-01-20T18:30")
    r = skip(env, first["id"], remove_uploads=True)
    assert r.json()["uploads_removed"] == []
    assert "Another post still uses it (Wed 20 Jan 6:30 pm)" in r.json()["uploads_kept"][0]["reason"]
    assert upload_status(env, up["id"]) == sm.RECEIVED


def test_skip_never_removes_another_centres_upload(env):
    up = upload(env)  # Bentleigh East's photo, used in a Rouse Hill library post
    post = make_post(env, [up["id"]], center="RH01", brand="Gem Kids Academy")
    r = skip(env, post["id"], who="ho", remove_uploads=True)
    assert r.json()["uploads_removed"] == [] and "another centre" in r.json()["uploads_kept"][0]["reason"]
    assert upload_status(env, up["id"]) == sm.RECEIVED
