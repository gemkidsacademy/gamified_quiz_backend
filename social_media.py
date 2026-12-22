"""
Social media routine for franchise centres, in the Gem AI admin.

Every week each centre's franchisee uploads photos, videos and notes
(with a consent tick for any child shown) from the Social media tab at
gemai.gemkidsacademy.com.au/admin. Claude drafts the centre's posts from
them, the franchisee confirms local facts, head office approves, and the
approved posts are scheduled to the centre's Facebook and Instagram.

Plan: "Social media routine inside Gem AI" (Claude Doc, Dec 2026).

Who can do what
---------------
* Centre admins (CENTER_ADMIN logins) see and change only their own
  centre: upload, delete their own unused uploads, confirm a drafted post
  or ask for changes.
* Head office: admin logins whose username is listed in the Railway
  variable SOCIAL_HEAD_OFFICE_USERNAMES (comma separated). They see every
  centre, draft and edit posts, approve, skip, and mark posts as scheduled.
* The Sunday drafting agent (Claude) uses its own key, sent in the
  X-Social-Agent-Key header and matching the Railway variable
  SOCIAL_AGENT_KEY. It is not a login: it can read every centre's uploads
  and posts, save draft posts and attach their finished image, and
  nothing else (no approving, deleting, centre checks or other Gem AI
  data). Changing the variable cuts it off.
* Teachers, parents and students cannot use these endpoints.

Because uploads can show children, every endpoint refuses to work
(503) until AUTH_TOKEN_SECRET is set, whatever AUTH_MODE says.

Storage
-------
Files go straight from the browser to a private Railway storage bucket
through short-lived presigned links; the backend never streams videos.
Railway variables (Railway fills these in when the bucket is connected to
this service, as variable references):

SOCIAL_BUCKET_ENDPOINT     the bucket's ENDPOINT
SOCIAL_BUCKET_NAME         the bucket's BUCKET
SOCIAL_BUCKET_ACCESS_KEY   the bucket's ACCESS_KEY_ID
SOCIAL_BUCKET_SECRET_KEY   the bucket's SECRET_ACCESS_KEY
SOCIAL_BUCKET_REGION       the bucket's REGION (optional, default "auto")
SOCIAL_ALLOWED_ORIGINS     optional, websites allowed to upload
                           (default https://gemai.gemkidsacademy.com.au)

Weekly timing
-------------
Uploads are due Saturday 8 pm in the centre's own time zone (never
Sydney or UTC by default); Claude reads them on Sunday and drafts the
posts. An upload belongs to the "cycle" whose deadline is the next
Saturday 8 pm at the centre; the cycle is named by the Monday of that
week.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Callable, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Session, declarative_base

import auth

SocialBase = declarative_base()

BRANDS = ["Gem Kids Academy", "RoboThink"]
FORMATS = ["post", "reel", "story"]
PLATFORMS = ["facebook", "instagram"]

PHOTO_TYPES = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "image/heic": "heic",
    "image/heif": "heif",
}
VIDEO_TYPES = {
    "video/mp4": "mp4",
    "video/quicktime": "mov",
    "video/webm": "webm",
}
MAX_PHOTO_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 500 * 1024 * 1024
MAX_CENTRE_BYTES_PER_CYCLE = 5 * 1024 * 1024 * 1024
MAX_NOTE_LENGTH = 1000
MAX_CAPTION_LENGTH = 2200  # Instagram's caption limit
LINK_TTL_SECONDS = 15 * 60
RETENTION_DAYS = 90  # Gem (21 Dec 2026): anything older is out of context, used or not
UNUSED_RETENTION_DAYS = RETENTION_DAYS
PICK_DAY_MARGIN_DAYS = 7  # a picked day must be this long before the 90-day clean-up

UPLOAD_DEADLINE_WEEKDAY = 5  # Saturday (Monday = 0)
UPLOAD_DEADLINE_TIME = time(20, 0)
DEFAULT_POST_TIME = time(18, 30)
DEFAULT_TIMEZONE = "Australia/Sydney"

# Upload statuses
UPLOADING = "uploading"  # link handed out, file not confirmed yet
RECEIVED = "received"  # ready for the agents
HELD = "held"  # shows children without consent: never used
USED = "used"  # in a scheduled post
REMOVED = "removed"  # deleted from storage

# Post statuses
DRAFT = "draft"
CHANGES_REQUESTED = "changes_requested"
CENTRE_CONFIRMED = "centre_confirmed"
APPROVED = "approved"
SCHEDULED = "scheduled"  # head office scheduled it by hand in Meta Business Suite
PUBLISHING = "publishing"  # Gem AI is sending it to Meta right now
PUBLISHED = "published"  # Gem AI published it through the Meta app
PUBLISH_FAILED = "publish_failed"  # Meta refused; head office can approve again to retry
LOCKED = {SCHEDULED, PUBLISHING, PUBLISHED}
SKIPPED = "skipped"


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


class SocialUpload(SocialBase):
    __tablename__ = "social_uploads"

    id = Column(Integer, primary_key=True, index=True)
    center_code = Column(String(50), nullable=False, index=True)
    brand = Column(String(50), nullable=False)
    kind = Column(String(10), nullable=False)  # photo | video
    object_key = Column(String(300), nullable=False, unique=True)
    original_filename = Column(String(255), nullable=True)
    content_type = Column(String(100), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    note = Column(Text, nullable=True)
    shows_children = Column(Boolean, nullable=False, default=False)
    consent_confirmed = Column(Boolean, nullable=False, default=False)
    cycle_week = Column(Date, nullable=False, index=True)
    status = Column(String(20), nullable=False, default=UPLOADING)
    review_note = Column(Text, nullable=True)
    uploaded_by = Column(String(150), nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)  # UTC
    finished_at = Column(DateTime, nullable=True)  # UTC
    removed_at = Column(DateTime, nullable=True)  # UTC


class SocialPost(SocialBase):
    __tablename__ = "social_posts"

    id = Column(Integer, primary_key=True, index=True)
    center_code = Column(String(50), nullable=False, index=True)
    brand = Column(String(50), nullable=False)
    format = Column(String(10), nullable=False, default="post")
    platforms = Column(String(50), nullable=False, default="facebook,instagram")
    caption = Column(Text, nullable=False, default="")
    upload_ids = Column(Text, nullable=False, default="[]")  # JSON list
    source = Column(String(20), nullable=False, default="uploads")  # uploads | library | artwork | theme
    scheduled_local = Column(String(16), nullable=False)  # YYYY-MM-DDTHH:MM, centre time
    scheduled_utc = Column(DateTime, nullable=False)
    time_zone = Column(String(100), nullable=False)
    week_start = Column(Date, nullable=False, index=True)  # Monday of the posting week, centre time
    needs_head_office = Column(Boolean, nullable=False, default=False)  # offers, prices
    status = Column(String(30), nullable=False, default=DRAFT)
    centre_comment = Column(Text, nullable=True)
    head_office_comment = Column(Text, nullable=True)
    created_by = Column(String(150), nullable=True)
    approved_by = Column(String(150), nullable=True)
    approved_at = Column(DateTime, nullable=True)
    scheduled_by = Column(String(150), nullable=True)
    # The finished image or video (branded artwork, cut reel) that will be
    # published. Head office approves exactly this file.
    asset_key = Column(String(300), nullable=True)
    asset_content_type = Column(String(100), nullable=True)
    asset_size_bytes = Column(Integer, nullable=True)
    asset_pending_key = Column(String(300), nullable=True)  # link handed out, not finished
    # Fingerprint of the finished file: the same image never goes on the
    # same Page and platform twice, but two different images cut from one
    # upload may (Gem, 22 Dec 2026).
    asset_sha256 = Column(String(64), nullable=True)
    # A spare post: drafted when uploads allow more than 3 posts a week. It
    # never publishes until a centre or head office moves it into a week.
    is_reserve = Column(Boolean, nullable=False, default=False)
    meta_result = Column(Text, nullable=True)  # JSON {"facebook": id, "instagram": id}
    publish_error = Column(Text, nullable=True)
    published_at = Column(DateTime, nullable=True)  # UTC
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow)


class SocialMediaUse(SocialBase):
    """The media register: which file went on which Page and platform."""

    __tablename__ = "social_media_uses"

    id = Column(Integer, primary_key=True, index=True)
    upload_id = Column(Integer, ForeignKey("social_uploads.id"), nullable=False, index=True)
    post_id = Column(Integer, ForeignKey("social_posts.id"), nullable=False)
    center_code = Column(String(50), nullable=False)
    brand = Column(String(50), nullable=False)
    platform = Column(String(20), nullable=False)
    used_at = Column(DateTime, nullable=False, default=utcnow)


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def zone(tz_name: Optional[str]) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name or DEFAULT_TIMEZONE)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo(DEFAULT_TIMEZONE)


def to_local(utc_naive: datetime, tz_name: str) -> datetime:
    return utc_naive.replace(tzinfo=timezone.utc).astimezone(zone(tz_name))


def cycle_for(utc_naive: datetime, tz_name: str) -> date:
    """Monday (centre date) of the cycle an upload made at this moment joins.

    Before Saturday 8 pm local it joins this week's cycle; after it, next
    week's.
    """
    local = to_local(utc_naive, tz_name)
    monday = local.date() - timedelta(days=local.weekday())
    deadline = datetime.combine(
        monday + timedelta(days=UPLOAD_DEADLINE_WEEKDAY), UPLOAD_DEADLINE_TIME
    )
    if local.replace(tzinfo=None) >= deadline:
        monday += timedelta(days=7)
    return monday


def deadline_for(cycle_week: date, tz_name: str) -> datetime:
    """The cycle's upload deadline as an aware datetime in the centre's zone."""
    return datetime.combine(
        cycle_week + timedelta(days=UPLOAD_DEADLINE_WEEKDAY),
        UPLOAD_DEADLINE_TIME,
        tzinfo=zone(tz_name),
    )


def parse_local(value: str, tz_name: str) -> datetime:
    """'2027-01-14T18:30' at the centre -> naive UTC. Raises ValueError."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", value or ""):
        raise ValueError("Use the format YYYY-MM-DDTHH:MM.")
    naive = datetime.strptime(value, "%Y-%m-%dT%H:%M")
    aware = naive.replace(tzinfo=zone(tz_name))
    return aware.astimezone(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


class Storage:
    """What the router needs from the bucket. Tests use a fake."""

    def upload_link(self, key: str, content_type: str) -> str: ...

    def view_link(self, key: str, ttl: int = LINK_TTL_SECONDS) -> str: ...

    def size_of(self, key: str) -> Optional[int]: ...

    def delete(self, key: str) -> None: ...

    def read_chunks(self, key: str) -> Iterable[bytes]: ...

    def write(self, key: str, fileobj, content_type: str) -> None: ...


class BucketStorage(Storage):
    def __init__(self, endpoint, bucket, access_key, secret_key, region="auto", origins=None):
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region or "auto",
            config=Config(signature_version="s3v4"),
        )
        self.origins = origins or []
        self._cors_done = False

    def _ensure_cors(self):
        """Let the admin website upload straight to the bucket (once per process)."""
        if self._cors_done or not self.origins:
            return
        try:
            self.client.put_bucket_cors(
                Bucket=self.bucket,
                CORSConfiguration={
                    "CORSRules": [
                        {
                            "AllowedOrigins": self.origins,
                            "AllowedMethods": ["PUT", "GET"],
                            "AllowedHeaders": ["*"],
                            "MaxAgeSeconds": 3600,
                        }
                    ]
                },
            )
            self._cors_done = True
        except Exception as exc:  # keep working; uploads will show the error
            print(f"[SOCIAL] could not set bucket CORS: {exc}")

    def upload_link(self, key, content_type):
        self._ensure_cors()
        return self.client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type},
            ExpiresIn=LINK_TTL_SECONDS,
        )

    def view_link(self, key, ttl=LINK_TTL_SECONDS):
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=ttl,
        )

    def size_of(self, key):
        try:
            return int(self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"])
        except Exception:
            return None

    def delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def read_chunks(self, key):
        body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"]
        return body.iter_chunks(chunk_size=1024 * 1024)

    def write(self, key, fileobj, content_type):
        self.client.upload_fileobj(fileobj, self.bucket, key, ExtraArgs={"ContentType": content_type})


def storage_from_env() -> Optional[Storage]:
    values = {
        name: os.getenv(f"SOCIAL_BUCKET_{name}", "").strip()
        for name in ("ENDPOINT", "NAME", "ACCESS_KEY", "SECRET_KEY")
    }
    if not all(values.values()):
        return None
    origins = [
        o.strip().rstrip("/")
        for o in os.getenv(
            "SOCIAL_ALLOWED_ORIGINS", "https://gemai.gemkidsacademy.com.au"
        ).split(",")
        if o.strip()
    ]
    return BucketStorage(
        values["ENDPOINT"],
        values["NAME"],
        values["ACCESS_KEY"],
        values["SECRET_KEY"],
        os.getenv("SOCIAL_BUCKET_REGION", "auto").strip() or "auto",
        origins,
    )


# ---------------------------------------------------------------------------
# Who is calling
# ---------------------------------------------------------------------------


@dataclass
class Caller:
    username: str
    center_code: Optional[str]
    head_office: bool
    agent: bool = False

    @property
    def sees_all(self) -> bool:
        return self.head_office or self.agent

    def can_see(self, center_code: str) -> bool:
        return self.sees_all or (bool(self.center_code) and self.center_code == center_code)


def head_office_usernames() -> set:
    return {
        u.strip().lower()
        for u in os.getenv("SOCIAL_HEAD_OFFICE_USERNAMES", "").split(",")
        if u.strip()
    }


AGENT_HEADER = "x-social-agent-key"
AGENT_NAME = "claude-drafting-agent"
MIN_AGENT_KEY_LENGTH = 32


def agent_key() -> Optional[str]:
    key = (os.getenv("SOCIAL_AGENT_KEY") or "").strip()
    return key if len(key) >= MIN_AGENT_KEY_LENGTH else None


def caller_from(request: Request) -> Caller:
    if not auth._secret():
        raise HTTPException(
            status_code=503,
            detail="Social media uploads are switched off until Gem AI login checks are on.",
        )
    sent_key = request.headers.get(AGENT_HEADER)
    if sent_key is not None:
        key = agent_key()
        if not key or not hmac.compare_digest(sent_key.strip().encode(), key.encode()):
            raise HTTPException(status_code=401, detail="Drafting key not recognised.")
        return Caller(username=AGENT_NAME, center_code=None, head_office=False, agent=True)
    claims = auth.decode_token(auth._token_from_scope(request.scope))
    if not claims:
        raise HTTPException(status_code=401, detail="Please log in again.")
    if claims.get("kind") != "admin":
        raise HTTPException(status_code=403, detail="Only centre admins and head office can use Social media.")
    username = str(claims.get("sub") or "")
    return Caller(
        username=username,
        center_code=claims.get("center_code"),
        head_office=username.lower() in head_office_usernames(),
    )


def require_head_office(caller: Caller) -> None:
    if not caller.head_office:
        raise HTTPException(status_code=403, detail="Only head office can do this.")


def require_drafter(caller: Caller) -> None:
    """Head office, or the drafting agent."""
    if not caller.sees_all:
        raise HTTPException(status_code=403, detail="Only head office can do this.")


def refuse_agent(caller: Caller) -> None:
    if caller.agent:
        raise HTTPException(status_code=403, detail="The drafting agent can't do this.")


def pick_centre(caller: Caller, requested: Optional[str]) -> str:
    """Centre admins always get their own centre; head office must name one."""
    if caller.sees_all:
        if not requested:
            raise HTTPException(status_code=400, detail="Choose a centre.")
        return requested
    if not caller.center_code:
        raise HTTPException(status_code=403, detail="This login has no centre.")
    if requested and requested != caller.center_code:
        raise HTTPException(status_code=403, detail="You can only see your own centre.")
    return caller.center_code


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def safe_filename(name: str) -> str:
    base = os.path.basename(name or "file")
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-.")
    return (base or "file")[:80]


def validate_upload(data: dict) -> dict:
    errors = {}
    brand = (data.get("brand") or "").strip()
    if brand not in BRANDS:
        errors["brand"] = "Choose Gem Kids Academy or RoboThink."
    content_type = (data.get("content_type") or "").strip().lower()
    if content_type in PHOTO_TYPES:
        kind, limit = "photo", MAX_PHOTO_BYTES
    elif content_type in VIDEO_TYPES:
        kind, limit = "video", MAX_VIDEO_BYTES
    else:
        kind, limit = None, 0
        errors["file"] = "Photos must be JPG, PNG, WEBP or HEIC; videos MP4, MOV or WEBM."
    try:
        size = int(data.get("size_bytes") or 0)
    except (TypeError, ValueError):
        size = 0
    if kind and size <= 0:
        errors["file"] = "The file is empty."
    elif kind and size > limit:
        errors["file"] = f"Each {kind} can be up to {limit // (1024 * 1024)} MB."
    note = (data.get("note") or "").strip()
    if len(note) > MAX_NOTE_LENGTH:
        errors["note"] = f"Keep the note under {MAX_NOTE_LENGTH} characters."
    shows_children = truthy(data.get("shows_children"))
    consent = truthy(data.get("consent_confirmed"))
    if errors:
        raise HTTPException(status_code=422, detail={"errors": errors})
    return {
        "brand": brand,
        "kind": kind,
        "content_type": content_type,
        "size_bytes": size,
        "note": note or None,
        "shows_children": shows_children,
        "consent_confirmed": consent if shows_children else False,
        "original_filename": safe_filename(data.get("filename") or ""),
    }


def upload_ids_of(post: SocialPost) -> List[int]:
    try:
        return [int(i) for i in json.loads(post.upload_ids or "[]")]
    except (TypeError, ValueError):
        return []


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def upload_out(u: SocialUpload, storage: Optional[Storage], tz_name: str) -> dict:
    out = {
        "id": u.id,
        "center_code": u.center_code,
        "brand": u.brand,
        "kind": u.kind,
        "filename": u.original_filename,
        "size_bytes": u.size_bytes,
        "note": u.note,
        "shows_children": u.shows_children,
        "consent_confirmed": u.consent_confirmed,
        "cycle_week": u.cycle_week.isoformat(),
        "status": u.status,
        "review_note": u.review_note,
        "uploaded_by": u.uploaded_by,
        "uploaded_local": to_local(u.finished_at or u.created_at, tz_name).strftime("%Y-%m-%d %H:%M"),
        "view_url": None,
    }
    if storage and u.status in {RECEIVED, HELD, USED}:
        out["view_url"] = storage.view_link(u.object_key)
    return out


def post_out(p: SocialPost, storage: Optional["Storage"] = None, checks: Optional[List[dict]] = None) -> dict:
    out = {
        "id": p.id,
        "center_code": p.center_code,
        "brand": p.brand,
        "format": p.format,
        "platforms": [x for x in (p.platforms or "").split(",") if x],
        "caption": p.caption,
        "upload_ids": upload_ids_of(p),
        "source": p.source,
        "scheduled_local": p.scheduled_local,
        "time_zone": p.time_zone,
        "week_start": p.week_start.isoformat(),
        "needs_head_office": p.needs_head_office,
        "status": p.status,
        "centre_comment": p.centre_comment,
        "head_office_comment": p.head_office_comment,
        "approved_by": p.approved_by,
        "has_asset": bool(p.asset_key),
        "reserve": bool(p.is_reserve),
        "publish_error": p.publish_error,
        "published_at": p.published_at.isoformat() + "Z" if p.published_at else None,
        "asset_content_type": p.asset_content_type,
    }
    if storage is not None and p.asset_key:
        out["asset_url"] = storage.view_link(p.asset_key)
    if checks is not None:
        out["checks"] = checks
    return out


# Columns added after social_posts first went live. create_all() never
# alters an existing table, so add them here (safe to run on every start).
LATER_POST_COLUMNS = {
    "asset_key": "VARCHAR(300)",
    "asset_content_type": "VARCHAR(100)",
    "asset_size_bytes": "INTEGER",
    "asset_pending_key": "VARCHAR(300)",
    "asset_sha256": "VARCHAR(64)",
    "meta_result": "TEXT",
    "publish_error": "TEXT",
    "published_at": "TIMESTAMP",
    "is_reserve": "BOOLEAN NOT NULL DEFAULT FALSE",
}


def add_missing_columns(engine) -> List[str]:
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    if "social_posts" not in inspector.get_table_names():
        return []
    have = {c["name"] for c in inspector.get_columns("social_posts")}
    added = []
    with engine.begin() as conn:
        for name, sql_type in LATER_POST_COLUMNS.items():
            if name not in have:
                conn.execute(text(f"ALTER TABLE social_posts ADD COLUMN {name} {sql_type}"))
                added.append(name)
    return added


# ---------------------------------------------------------------------------
# Content rules (set by head office, Dec 2026)
# ---------------------------------------------------------------------------
# * Each brand has its own link: Gem posts use the Gem contact page,
#   RoboThink posts use the RoboThink trial-class page. No other links.
# * Facebook allows only about 8 posts with a link in the caption per Page
#   per month. Past that, put the link in the image or rely on the Page's
#   website button.
# * Captions never name children.
#
# SOCIAL_GEM_LINK             default https://gemkidsacademy.com.au/contact
# SOCIAL_ROBOTHINK_LINK       the RoboThink trial-class link
# SOCIAL_MONTHLY_LINK_LIMIT   default 8

DEFAULT_GEM_LINK = "https://gemkidsacademy.com.au/contact"
DEFAULT_MONTHLY_LINK_LIMIT = 8
BLOCK = "block"  # head office can't approve until it's fixed
CONFIRM = "confirm"  # head office can approve after confirming it's fine

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s)\]>,]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com\.au|net\.au|org\.au|com|net|org|au|io|co)(?:/[^\s)\]>,]*)?",
    re.IGNORECASE,
)


def brand_link(brand: str) -> Optional[str]:
    if brand == "RoboThink":
        return (os.getenv("SOCIAL_ROBOTHINK_LINK") or "").strip() or None
    return (os.getenv("SOCIAL_GEM_LINK") or "").strip() or DEFAULT_GEM_LINK


def monthly_link_limit() -> int:
    try:
        return max(0, int(os.getenv("SOCIAL_MONTHLY_LINK_LIMIT") or DEFAULT_MONTHLY_LINK_LIMIT))
    except ValueError:
        return DEFAULT_MONTHLY_LINK_LIMIT


def links_in(caption: str) -> List[str]:
    return [m.group(0).rstrip(".!?;:") for m in URL_PATTERN.finditer(caption or "")]


def host_of(link: str) -> str:
    link = re.sub(r"^https?://", "", link.strip(), flags=re.IGNORECASE)
    host = link.split("/")[0].lower()
    return host[4:] if host.startswith("www.") else host


def name_words(names: Iterable[str]) -> set:
    """Each part of each child's name, 3+ letters, e.g. "Ava Lee" -> {"Ava", "Lee"}."""
    words = set()
    for name in names or []:
        for part in re.split(r"[\s\-']+", name or ""):
            part = part.strip(".,")
            if len(part) >= 3 and part.isalpha():
                words.add(part[0].upper() + part[1:].lower())
    return words


def caption_checks(caption: str, brand: str, links_used: int, child_names: Iterable[str] = ()) -> List[dict]:
    """Problems with a caption, as [{"rule", "level", "message"}].

    links_used: posts with a caption link already approved for the same
    Facebook Page (centre + brand) in the same calendar month.
    """
    problems = []
    links = links_in(caption)
    right = brand_link(brand)
    if links:
        if not right:
            problems.append({
                "rule": "brand_link",
                "level": BLOCK,
                "message": f"The {brand} link isn't set up yet, so the caption can't include a link.",
            })
        else:
            wrong = [l for l in links if host_of(l) != host_of(right)]
            if wrong:
                problems.append({
                    "rule": "brand_link",
                    "level": BLOCK,
                    "message": f"{brand} posts can only link to {right}. Remove {', '.join(wrong)}.",
                })
        limit = monthly_link_limit()
        if links_used >= limit:
            problems.append({
                "rule": "monthly_links",
                "level": BLOCK,
                "message": (
                    f"This Page has used its {limit} caption links for the month. "
                    "Take the link out and put it in the image, or rely on the Page's website button."
                ),
            })
    found = sorted(w for w in name_words(child_names) if re.search(rf"\b{re.escape(w)}\b", caption or ""))
    if found:
        problems.append({
            "rule": "child_names",
            "level": CONFIRM,
            "message": (
                f"The caption may name a child ({', '.join(found)}). "
                "Captions never name children; confirm these words aren't names before approving."
            ),
        })
    return problems


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Meta (Facebook and Instagram)
# ---------------------------------------------------------------------------
# META_SYSTEM_USER_TOKEN  The "gem-ai-poster" system user's token from the
#                         GemKidsAcademy business portfolio. Head office only:
#                         it is never sent to the browser.

GRAPH_URL = "https://graph.facebook.com"
NEEDED_PERMISSIONS = [
    "pages_show_list",
    "pages_manage_posts",
    "pages_read_engagement",
    "read_insights",
    "business_management",
    "instagram_basic",
    "instagram_content_publish",
    "instagram_manage_insights",
]


def meta_token() -> Optional[str]:
    token = os.getenv("META_SYSTEM_USER_TOKEN", "").strip()
    return token or None


def _graph_get(path: str, params: dict) -> dict:
    import requests

    response = requests.get(f"{GRAPH_URL}/{path.lstrip('/')}", params=params, timeout=20)
    data = response.json() if response.content else {}
    if response.status_code >= 400 or "error" in data:
        message = (data.get("error") or {}).get("message") or f"HTTP {response.status_code}"
        raise RuntimeError(message)
    return data


def meta_status(token: Optional[str], graph_get: Callable[[str, dict], dict] = _graph_get) -> dict:
    """What the posting key can reach. Reads only; never posts. Never returns the token."""
    if not token:
        return {"connected": False, "problem": "META_SYSTEM_USER_TOKEN isn't set on the backend yet."}
    try:
        me = graph_get("me", {"fields": "id,name", "access_token": token})
        granted = graph_get("me/permissions", {"access_token": token}).get("data", [])
        pages = graph_get(
            "me/accounts",
            {
                "fields": "id,name,instagram_business_account{id,username}",
                "limit": 100,
                "access_token": token,
            },
        ).get("data", [])
    except Exception as exc:
        return {"connected": False, "problem": f"Meta refused the key: {exc}"}
    have = {p.get("permission") for p in granted if p.get("status") == "granted"}
    return {
        "connected": True,
        "system_user": me.get("name"),
        "missing_permissions": [p for p in NEEDED_PERMISSIONS if p not in have],
        "pages": [
            {
                "id": p.get("id"),
                "name": p.get("name"),
                "instagram": (p.get("instagram_business_account") or {}).get("username"),
            }
            for p in pages
        ],
    }


# ---------------------------------------------------------------------------
# Publishing approved posts (Facebook and Instagram)
# ---------------------------------------------------------------------------
# Off unless the Railway variable SOCIAL_AUTO_PUBLISH is "on". When on, a
# job every few minutes publishes posts that head office approved, once
# their time (centre time) has come, to the centre's own Page for that
# brand. Only approved posts with a finished file are ever sent.

BRAND_PAGE_WORDS = {"Gem Kids Academy": ["gem kids academy"], "RoboThink": ["robothink", "robo think"]}
LINK_IN_BIO = "Link in our bio."


def auto_publish_on() -> bool:
    return (os.getenv("SOCIAL_AUTO_PUBLISH") or "").strip().lower() in {"on", "1", "true", "yes"}


def page_for(pages: List[dict], brand: str, centre_name: str) -> Optional[dict]:
    """The Page whose name has the brand and the centre's suburb in it,
    e.g. "Gem Kids Academy Rouse Hill" for Gem at "Rouse hill". Exactly one
    match or nothing, so a post never goes to a guessed Page."""
    words = BRAND_PAGE_WORDS.get(brand, [])
    suburb = (centre_name or "").strip().lower()
    if not suburb or not words:
        return None
    found = [
        p for p in pages
        if suburb in (p.get("name") or "").lower() and any(w in (p.get("name") or "").lower() for w in words)
    ]
    return found[0] if len(found) == 1 else None


def instagram_caption(caption: str) -> str:
    """Instagram doesn't make caption links clickable: take them out and
    point to the bio instead."""
    links = links_in(caption)
    if not links:
        return caption
    text = caption
    for link in links:
        text = text.replace(link, "")
    text = re.sub(r"[ \t]+([.,!?])", r"\1", text)
    text = re.sub(r":\s*(\n|$)", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    if LINK_IN_BIO.lower() not in text.lower():
        text = text.rstrip() + "\n\n" + LINK_IN_BIO
    return text


def _graph_post(path: str, params: dict) -> dict:
    import requests

    response = requests.post(f"{GRAPH_URL}/{path.lstrip('/')}", data=params, timeout=60)
    data = response.json() if response.content else {}
    if response.status_code >= 400 or "error" in data:
        message = (data.get("error") or {}).get("message") or f"HTTP {response.status_code}"
        raise RuntimeError(message)
    return data


class MetaPublisher:
    """Publishes one post to a Page and its Instagram account."""

    def __init__(self, token: str, graph_get=_graph_get, graph_post=_graph_post, sleep=None):
        import time as _time

        self.token = token
        self.get = graph_get
        self.post = graph_post
        self.sleep = sleep or _time.sleep
        self._pages = None

    def pages(self) -> List[dict]:
        if self._pages is None:
            self._pages = [
                {
                    "id": p.get("id"),
                    "name": p.get("name"),
                    "page_token": p.get("access_token"),
                    "instagram_id": (p.get("instagram_business_account") or {}).get("id"),
                }
                for p in self.get(
                    "me/accounts",
                    {"fields": "id,name,access_token,instagram_business_account{id}", "limit": 100, "access_token": self.token},
                ).get("data", [])
            ]
        return self._pages

    def facebook(self, page: dict, caption: str, file_url: str, is_video: bool) -> str:
        if is_video:
            data = self.post(f"{page['id']}/videos", {"file_url": file_url, "description": caption, "access_token": page["page_token"]})
        else:
            data = self.post(f"{page['id']}/photos", {"url": file_url, "caption": caption, "access_token": page["page_token"]})
        return str(data.get("post_id") or data.get("id"))

    def instagram(self, page: dict, caption: str, file_url: str, is_video: bool) -> str:
        if not page.get("instagram_id"):
            raise RuntimeError(f"{page['name']} has no linked Instagram account.")
        params = {"caption": caption, "access_token": page["page_token"]}
        if is_video:
            params.update({"media_type": "REELS", "video_url": file_url})
        else:
            params["image_url"] = file_url
        container = self.post(f"{page['instagram_id']}/media", params)["id"]
        for _ in range(30):  # Meta processes the file first (videos take longer)
            state = self.get(container, {"fields": "status_code", "access_token": page["page_token"]}).get("status_code")
            if state in (None, "FINISHED"):
                break
            if state in ("ERROR", "EXPIRED"):
                raise RuntimeError(f"Instagram couldn't process the file ({state}).")
            self.sleep(10)
        else:
            raise RuntimeError("Instagram took too long to process the file.")
        data = self.post(f"{page['instagram_id']}/media_publish", {"creation_id": container, "access_token": page["page_token"]})
        return str(data.get("id"))


def record_media_use(db: Session, post: "SocialPost", platforms: Iterable[str], when: datetime) -> None:
    for upload_id in upload_ids_of(post):
        upload = db.query(SocialUpload).filter(SocialUpload.id == upload_id).first()
        if upload:
            upload.status = USED
        for platform in platforms:
            db.add(
                SocialMediaUse(
                    upload_id=upload_id,
                    post_id=post.id,
                    center_code=post.center_code,
                    brand=post.brand,
                    platform=platform,
                    used_at=when,
                )
            )


def formatted_local(value: Optional[str]) -> str:
    """'2027-01-19T18:30' -> 'Tue 19 Jan 6:30 pm'."""
    try:
        d = datetime.strptime(value or "", "%Y-%m-%dT%H:%M")
    except ValueError:
        return value or ""
    hour = d.hour % 12 or 12
    return f"{d.strftime('%a')} {d.day} {d.strftime('%b')} {hour}:{d.minute:02d} {'am' if d.hour < 12 else 'pm'}"


def fingerprint(storage: "Storage", key: str) -> Optional[str]:
    """SHA-256 of a stored file, or None if it can't be read."""
    try:
        digest = hashlib.sha256()
        for chunk in storage.read_chunks(key):
            digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def next_free_slot(db: Session, post: "SocialPost", now_utc: datetime, days: int = 14) -> str:
    """The next 6:30 pm (centre time) still ahead, on a day with no other
    post of the same brand at that centre. Returns 'YYYY-MM-DDTHH:MM'."""
    tz = zone(post.time_zone)
    local_now = now_utc.replace(tzinfo=timezone.utc).astimezone(tz)
    taken = {
        (p.scheduled_local or "")[:10]
        for p in db.query(SocialPost).filter(
            SocialPost.center_code == post.center_code,
            SocialPost.brand == post.brand,
            SocialPost.id != post.id,
            SocialPost.is_reserve.is_(False),
            SocialPost.status != SKIPPED,
        )
    }
    day = local_now.date()
    first = None
    for _ in range(days):
        slot = datetime.combine(day, DEFAULT_POST_TIME, tzinfo=tz)
        if slot > local_now:
            first = first or slot
            if day.isoformat() not in taken:
                return slot.strftime("%Y-%m-%dT%H:%M")
        day += timedelta(days=1)
    return first.strftime("%Y-%m-%dT%H:%M")


def publish_due(
    db: Session,
    storage: "Storage",
    publisher: MetaPublisher,
    now_utc: datetime,
    centre_names: Dict[str, str],
    limit: int = 10,
) -> List[dict]:
    """Publish approved posts whose time has come. Safe to run from several
    processes: each post is claimed with one UPDATE before it is sent."""
    from sqlalchemy import update

    results = []
    due = (
        db.query(SocialPost.id)
        .filter(
            SocialPost.status == APPROVED,
            SocialPost.scheduled_utc <= now_utc,
            SocialPost.asset_key.isnot(None),
            SocialPost.is_reserve.is_(False),
        )
        .order_by(SocialPost.scheduled_utc)
        .limit(limit)
        .all()
    )
    for (post_id,) in due:
        claimed = db.execute(
            update(SocialPost)
            .where(SocialPost.id == post_id, SocialPost.status == APPROVED)
            .values(status=PUBLISHING, updated_at=now_utc)
        ).rowcount
        db.commit()
        if claimed != 1:
            continue
        post = db.get(SocialPost, post_id)
        done = json.loads(post.meta_result or "{}")
        errors = []
        try:
            page = page_for(publisher.pages(), post.brand, centre_names.get(post.center_code, ""))
            if not page:
                raise RuntimeError(
                    f"No single {post.brand} Page found for {centre_names.get(post.center_code, post.center_code)}."
                )
            is_video = (post.asset_content_type or "").startswith("video/")
            file_url = storage.view_link(post.asset_key, 3600)
            for platform in [x for x in post.platforms.split(",") if x]:
                if platform in done:
                    continue  # already published on an earlier try
                try:
                    if platform == "facebook":
                        done[platform] = publisher.facebook(page, post.caption, file_url, is_video)
                    elif platform == "instagram":
                        done[platform] = publisher.instagram(page, instagram_caption(post.caption), file_url, is_video)
                except Exception as exc:
                    errors.append(f"{platform}: {exc}")
        except Exception as exc:
            errors.append(str(exc))
        new_platforms = [p for p in done if p not in json.loads(post.meta_result or "{}")]
        post.meta_result = json.dumps(done)
        if new_platforms:
            record_media_use(db, post, new_platforms, now_utc)
        if errors:
            post.status = PUBLISH_FAILED
            post.publish_error = "; ".join(errors)[:2000]
        else:
            post.status = PUBLISHED
            post.publish_error = None
            post.published_at = now_utc
        post.updated_at = now_utc
        db.commit()
        results.append({"post_id": post.id, "status": post.status, "meta": done, "error": post.publish_error})
    return results


def run_publish_job(session_factory, storage_factory=None, list_centres=None, now=utcnow) -> List[dict]:
    """Called by the backend's scheduler. Does nothing unless switched on."""
    if not auto_publish_on():
        return []
    token = meta_token()
    storage = (storage_factory or storage_from_env)()
    if not token or storage is None:
        return []
    db = session_factory()
    try:
        names = {c["center_code"]: c.get("center_name") or "" for c in (list_centres(db) if list_centres else [])}
        return publish_due(db, storage, MetaPublisher(token), now(), names)
    finally:
        db.close()


def create_router(
    session_factory: Callable[[], Session],
    time_zone_for_centre: Callable[[Session, str], str],
    list_centres: Callable[[Session], List[dict]],
    storage_factory: Callable[[], Optional[Storage]] = storage_from_env,
    now: Callable[[], datetime] = utcnow,
    meta_status_factory: Callable[[], dict] = lambda: meta_status(meta_token()),
    child_names_for_centre: Callable[[Session, str], List[str]] = lambda db, code: [],
    publish_job: Optional[Callable[[], List[dict]]] = None,
) -> APIRouter:
    """list_centres(db) -> [{"center_code", "center_name"}].
    child_names_for_centre(db, code) -> the centre's students' names, so
    captions can be checked for them."""
    router = APIRouter(prefix="/social")

    @contextmanager
    def db_session():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def need_storage() -> Storage:
        storage = storage_factory()
        if storage is None:
            raise HTTPException(
                status_code=503,
                detail="The social media storage bucket isn't connected yet.",
            )
        return storage

    def get_upload(db, upload_id, caller) -> SocialUpload:
        upload = db.query(SocialUpload).filter(SocialUpload.id == upload_id).first()
        if not upload or not caller.can_see(upload.center_code):
            raise HTTPException(status_code=404, detail="Upload not found.")
        return upload

    def get_post(db, post_id, caller) -> SocialPost:
        post = db.query(SocialPost).filter(SocialPost.id == post_id).first()
        if not post or not caller.can_see(post.center_code):
            raise HTTPException(status_code=404, detail="Post not found.")
        return post

    def check_post_media(db, center_code, ids: Iterable[int]) -> List[int]:
        ids = [int(i) for i in ids]
        if not ids:
            return []
        uploads = db.query(SocialUpload).filter(SocialUpload.id.in_(ids)).all()
        found = {u.id: u for u in uploads}
        for i in ids:
            u = found.get(i)
            if not u or u.status not in {RECEIVED, USED}:
                raise HTTPException(status_code=422, detail=f"Upload {i} can't be used.")
            if u.shows_children and not u.consent_confirmed:
                raise HTTPException(status_code=422, detail=f"Upload {i} shows children without consent.")
        return ids

    def published_twins(db, post: SocialPost) -> List[SocialMediaUse]:
        """Register entries of other posts on this Page and platform that
        carried the same finished image."""
        if not post.asset_sha256:
            return []
        platforms = [x for x in post.platforms.split(",") if x]
        return (
            db.query(SocialMediaUse)
            .join(SocialPost, SocialPost.id == SocialMediaUse.post_id)
            .filter(
                SocialPost.asset_sha256 == post.asset_sha256,
                SocialMediaUse.center_code == post.center_code,
                SocialMediaUse.brand == post.brand,
                SocialMediaUse.platform.in_(platforms),
                SocialMediaUse.post_id != post.id,
            )
            .all()
        )

    def upload_twins(db, post: SocialPost) -> List[SocialPost]:
        """Other live posts on this Page and platform made from the same upload."""
        mine = set(upload_ids_of(post))
        platforms = {x for x in post.platforms.split(",") if x}
        if not mine:
            return []
        others = db.query(SocialPost).filter(
            SocialPost.center_code == post.center_code,
            SocialPost.brand == post.brand,
            SocialPost.id != post.id,
            SocialPost.status != SKIPPED,
        )
        return [
            o for o in others
            if mine & set(upload_ids_of(o)) and platforms & {x for x in (o.platforms or "").split(",") if x}
        ]

    def check_repeats(db, post: SocialPost) -> None:
        """The same finished image never twice on the same Page (centre +
        brand) and platform. Different images cut from one upload are fine
        once a person confirms (see checks_for)."""
        twins = published_twins(db, post)
        if twins:
            raise HTTPException(
                status_code=409,
                detail=f"This image was already posted on {twins[0].platform} for this Page.",
            )
        if post.asset_sha256:
            return
        # No fingerprint (older posts): fall back to the upload itself.
        platforms = [x for x in post.platforms.split(",") if x]
        for upload_id in upload_ids_of(post):
            used = (
                db.query(SocialMediaUse)
                .filter(
                    SocialMediaUse.upload_id == upload_id,
                    SocialMediaUse.center_code == post.center_code,
                    SocialMediaUse.brand == post.brand,
                    SocialMediaUse.platform.in_(platforms),
                    SocialMediaUse.post_id != post.id,
                )
                .first()
            )
            if used:
                raise HTTPException(
                    status_code=409,
                    detail=f"Upload {upload_id} was already posted on {used.platform} for this Page.",
                )

    def links_used(db, post: SocialPost) -> int:
        """Approved or scheduled Facebook posts with a caption link on the
        same Page in the same month (centre time)."""
        if "facebook" not in (post.platforms or ""):
            return 0
        month = (post.scheduled_local or "")[:7]
        others = (
            db.query(SocialPost)
            .filter(
                SocialPost.center_code == post.center_code,
                SocialPost.brand == post.brand,
                SocialPost.status.in_([APPROVED, SCHEDULED, PUBLISHING, PUBLISHED]),
                SocialPost.is_reserve.is_(False),
                SocialPost.id != post.id,
            )
            .all()
        )
        return sum(
            1
            for o in others
            if (o.scheduled_local or "")[:7] == month and "facebook" in (o.platforms or "") and links_in(o.caption)
        )

    def checks_for(db, post: SocialPost, names_cache: Optional[dict] = None) -> List[dict]:
        if names_cache is not None and post.center_code in names_cache:
            names = names_cache[post.center_code]
        else:
            names = child_names_for_centre(db, post.center_code) or []
            if names_cache is not None:
                names_cache[post.center_code] = names
        problems = caption_checks(post.caption, post.brand, links_used(db, post), names)
        twins = upload_twins(db, post) if post.asset_sha256 else []
        if twins:
            when = ", ".join(sorted(o.scheduled_local.replace("T", " ") for o in twins))
            problems.append({
                "rule": "repeat_upload",
                "level": CONFIRM,
                "message": (
                    f"Made from the same upload as another post on this Page ({when}). "
                    "Confirm the finished images show different parts."
                ),
            })
        if not post.asset_key:
            problems.append({
                "rule": "finished_asset",
                "level": BLOCK,
                "message": "Attach the finished image or video, so head office approves exactly what will be published.",
            })
        return problems

    # -- overview ---------------------------------------------------------

    @router.get("/summary")
    def summary(request: Request, center_code: Optional[str] = Query(None)):
        caller = caller_from(request)
        with db_session() as db:
            centres = list_centres(db)
            if caller.sees_all and not center_code:
                return {
                    "head_office": True,
                    "centres": centres,
                    "brands": BRANDS,
                }
            code = pick_centre(caller, center_code)
            tz_name = time_zone_for_centre(db, code)
            cycle = cycle_for(now(), tz_name)
            uploads = (
                db.query(SocialUpload)
                .filter(
                    SocialUpload.center_code == code,
                    SocialUpload.cycle_week == cycle,
                    SocialUpload.status.in_([RECEIVED, HELD, USED]),
                )
                .all()
            )
            return {
                "head_office": caller.sees_all,
                "centres": centres if caller.sees_all else [c for c in centres if c.get("center_code") == code],
                "center_code": code,
                "time_zone": tz_name,
                "brands": BRANDS,
                "cycle_week": cycle.isoformat(),
                "upload_deadline_local": deadline_for(cycle, tz_name).strftime("%Y-%m-%d %H:%M"),
                "uploads_this_cycle": len(uploads),
                "held_this_cycle": sum(1 for u in uploads if u.status == HELD),
                "posts_waiting_for_centre": db.query(SocialPost)
                .filter(SocialPost.center_code == code, SocialPost.status == DRAFT)
                .count(),
            }

    # -- uploads ----------------------------------------------------------

    @router.post("/uploads/start")
    def start_upload(request: Request, data: dict = Body(...)):
        caller = caller_from(request)
        storage = need_storage()
        with db_session() as db:
            code = pick_centre(caller, data.get("center_code"))
            clean = validate_upload(data)
            tz_name = time_zone_for_centre(db, code)
            cycle = cycle_for(now(), tz_name)
            used_bytes = sum(
                u.size_bytes
                for u in db.query(SocialUpload).filter(
                    SocialUpload.center_code == code,
                    SocialUpload.cycle_week == cycle,
                    SocialUpload.status != REMOVED,
                )
            )
            if used_bytes + clean["size_bytes"] > MAX_CENTRE_BYTES_PER_CYCLE:
                raise HTTPException(
                    status_code=413,
                    detail="This week's upload allowance is used up. Please pick your best photos and videos.",
                )
            ext = (PHOTO_TYPES | VIDEO_TYPES)[clean["content_type"]]
            key = f"{code}/{cycle.isoformat()}/{uuid.uuid4().hex}.{ext}"
            upload = SocialUpload(
                center_code=code,
                object_key=key,
                cycle_week=cycle,
                status=UPLOADING,
                uploaded_by=caller.username,
                created_at=now(),
                **clean,
            )
            db.add(upload)
            db.commit()
            db.refresh(upload)
            return {
                "upload_id": upload.id,
                "upload_url": storage.upload_link(key, clean["content_type"]),
                "method": "PUT",
                "headers": {"Content-Type": clean["content_type"]},
                "expires_in": LINK_TTL_SECONDS,
            }

    @router.post("/uploads/{upload_id}/finish")
    def finish_upload(upload_id: int, request: Request):
        caller = caller_from(request)
        storage = need_storage()
        with db_session() as db:
            upload = get_upload(db, upload_id, caller)
            if upload.status != UPLOADING:
                return upload_out(upload, storage, time_zone_for_centre(db, upload.center_code))
            size = storage.size_of(upload.object_key)
            if size is None:
                raise HTTPException(status_code=409, detail="The file didn't arrive. Please try again.")
            limit = MAX_PHOTO_BYTES if upload.kind == "photo" else MAX_VIDEO_BYTES
            if size > limit:
                storage.delete(upload.object_key)
                upload.status = REMOVED
                upload.removed_at = now()
                db.commit()
                raise HTTPException(status_code=413, detail="The file is bigger than allowed.")
            upload.size_bytes = size
            upload.finished_at = now()
            if upload.shows_children and not upload.consent_confirmed:
                upload.status = HELD
                upload.review_note = "Shows children without a consent tick, so it won't be posted."
            else:
                upload.status = RECEIVED
            db.commit()
            return upload_out(upload, storage, time_zone_for_centre(db, upload.center_code))

    @router.get("/uploads")
    def list_uploads(
        request: Request,
        center_code: Optional[str] = Query(None),
        cycle_week: Optional[str] = Query(None),
        include_used: bool = Query(True),
    ):
        caller = caller_from(request)
        storage = storage_factory()
        with db_session() as db:
            code = pick_centre(caller, center_code)
            tz_name = time_zone_for_centre(db, code)
            q = db.query(SocialUpload).filter(
                SocialUpload.center_code == code,
                SocialUpload.status.in_([RECEIVED, HELD] + ([USED] if include_used else [])),
            )
            if cycle_week:
                try:
                    q = q.filter(SocialUpload.cycle_week == date.fromisoformat(cycle_week))
                except ValueError:
                    raise HTTPException(status_code=400, detail="cycle_week must be YYYY-MM-DD.")
            uploads = q.order_by(SocialUpload.id.desc()).limit(500).all()
            return {"uploads": [upload_out(u, storage, tz_name) for u in uploads]}

    def remove_skipped_uploads(db, post: SocialPost) -> dict:
        """Skip can also take the post's uploads out of the pool (Gem, 22 Dec
        2026), so a dropped picture never comes back in a later draft. An
        upload is kept when another post (any centre, not skipped) still
        uses it, when it was already published, or when it belongs to
        another centre."""
        removed, kept = [], []
        ids = upload_ids_of(post)
        if not ids:
            return {"uploads_removed": removed, "uploads_kept": kept}
        others = db.query(SocialPost).filter(SocialPost.id != post.id, SocialPost.status != SKIPPED).all()
        storage = storage_factory()
        for upload in db.query(SocialUpload).filter(SocialUpload.id.in_(ids)):
            if upload.status == REMOVED:
                continue
            sharing = [o for o in others if upload.id in upload_ids_of(o)]
            if upload.center_code != post.center_code:
                kept.append({"id": upload.id, "reason": "It belongs to another centre."})
            elif upload.status == USED:
                kept.append({"id": upload.id, "reason": "It has already been published."})
            elif sharing:
                when = ", ".join(sorted(formatted_local(o.scheduled_local) for o in sharing))
                kept.append({"id": upload.id, "reason": f"Another post still uses it ({when})."})
            else:
                if storage:
                    try:
                        storage.delete(upload.object_key)
                    except Exception as exc:  # the file may already be gone
                        print(f"[SOCIAL] could not delete {upload.object_key}: {exc}")
                upload.status = REMOVED
                upload.removed_at = now()
                removed.append(upload.id)
        return {"uploads_removed": removed, "uploads_kept": kept}

    @router.delete("/uploads/{upload_id}")
    def delete_upload(upload_id: int, request: Request):
        """Centre admins may delete unused uploads; head office may take down any.

        Taking down a used file also pulls it from posts not yet published
        by Meta (they go back to draft)."""
        caller = caller_from(request)
        refuse_agent(caller)
        storage = need_storage()
        with db_session() as db:
            upload = get_upload(db, upload_id, caller)
            if upload.status == REMOVED:
                return {"removed": True}
            if upload.status == USED and not caller.head_office:
                raise HTTPException(
                    status_code=403,
                    detail="This file is already in a scheduled post. Ask head office to take it down.",
                )
            storage.delete(upload.object_key)
            upload.status = REMOVED
            upload.removed_at = now()
            affected = []
            live = []
            for post in db.query(SocialPost).filter(
                SocialPost.center_code == upload.center_code,
                SocialPost.status != SKIPPED,
            ):
                ids = upload_ids_of(post)
                if upload.id in ids and post.status in {PUBLISHING, PUBLISHED}:
                    live.append(post.id)  # already on Facebook/Instagram: remove it there
                    continue
                if upload.id in ids:
                    post.upload_ids = json.dumps([i for i in ids if i != upload.id])
                    post.status = DRAFT
                    post.head_office_comment = "A file was taken down; please check this post."
                    post.updated_at = now()
                    affected.append(post.id)
            db.commit()
            return {"removed": True, "posts_returned_to_draft": affected, "published_posts_to_remove_in_meta": live}

    # -- posts ------------------------------------------------------------

    @router.get("/posts")
    def list_posts(
        request: Request,
        center_code: Optional[str] = Query(None),
        week_start: Optional[str] = Query(None),
    ):
        caller = caller_from(request)
        with db_session() as db:
            q = db.query(SocialPost)
            if caller.sees_all and not center_code:
                pass
            else:
                q = q.filter(SocialPost.center_code == pick_centre(caller, center_code))
            if week_start:
                try:
                    q = q.filter(SocialPost.week_start == date.fromisoformat(week_start))
                except ValueError:
                    raise HTTPException(status_code=400, detail="week_start must be YYYY-MM-DD.")
            posts = q.order_by(SocialPost.scheduled_utc).limit(500).all()
            storage = storage_factory()
            names_cache: dict = {}
            return {
                "posts": [
                    post_out(p, storage, checks_for(db, p, names_cache))
                    for p in posts
                ]
            }

    def apply_post_fields(db, post: SocialPost, data: dict, creating: bool):
        if creating or "brand" in data:
            if data.get("brand") not in BRANDS:
                raise HTTPException(status_code=422, detail="Choose Gem Kids Academy or RoboThink.")
            post.brand = data["brand"]
        if creating or "format" in data:
            fmt = data.get("format") or "post"
            if fmt not in FORMATS:
                raise HTTPException(status_code=422, detail="Format must be post, reel or story.")
            post.format = fmt
        if creating or "platforms" in data:
            platforms = data.get("platforms") or PLATFORMS
            if not platforms or any(p not in PLATFORMS for p in platforms):
                raise HTTPException(status_code=422, detail="Platforms must be facebook and/or instagram.")
            post.platforms = ",".join(p for p in PLATFORMS if p in platforms)
        if creating or "caption" in data:
            caption = (data.get("caption") or "").strip()
            if len(caption) > MAX_CAPTION_LENGTH:
                raise HTTPException(status_code=422, detail="Captions can be up to 2,200 characters.")
            post.caption = caption
        if creating or "source" in data:
            post.source = data.get("source") or "uploads"
        if "needs_head_office" in data:
            post.needs_head_office = truthy(data.get("needs_head_office"))
        if creating or "reserve" in data:
            post.is_reserve = truthy(data.get("reserve"))
        if creating or "upload_ids" in data:
            post.upload_ids = json.dumps(check_post_media(db, post.center_code, data.get("upload_ids") or []))
        if creating or "scheduled_local" in data:
            post.time_zone = time_zone_for_centre(db, post.center_code)
            value = data.get("scheduled_local") or ""
            try:
                post.scheduled_utc = parse_local(value, post.time_zone)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))
            post.scheduled_local = value
            local_day = datetime.strptime(value, "%Y-%m-%dT%H:%M").date()
            post.week_start = local_day - timedelta(days=local_day.weekday())

    @router.post("/posts")
    def create_post(request: Request, data: dict = Body(...)):
        """Head office, or the Sunday drafting agent, drafts a post."""
        caller = caller_from(request)
        require_drafter(caller)
        with db_session() as db:
            code = data.get("center_code")
            if not code or code not in {c.get("center_code") for c in list_centres(db)}:
                raise HTTPException(status_code=422, detail="Unknown centre.")
            post = SocialPost(center_code=code, created_by=caller.username, status=DRAFT, created_at=now(), updated_at=now())
            apply_post_fields(db, post, data, creating=True)
            db.add(post)
            db.commit()
            db.refresh(post)
            return post_out(post)

    @router.patch("/posts/{post_id}")
    def edit_post(post_id: int, request: Request, data: dict = Body(...)):
        """Head office edits a post. Any edit sends it back to the centre to check.
        The drafting agent may only rework posts that are still drafts or
        that the centre asked to change."""
        caller = caller_from(request)
        require_drafter(caller)
        with db_session() as db:
            post = get_post(db, post_id, caller)
            if post.status in LOCKED:
                raise HTTPException(status_code=409, detail="This post is already scheduled.")
            if caller.agent and post.status not in {DRAFT, CHANGES_REQUESTED}:
                raise HTTPException(status_code=403, detail="The drafting agent can only change drafts.")
            apply_post_fields(db, post, data, creating=False)
            post.status = DRAFT
            post.approved_by = None
            post.approved_at = None
            post.updated_at = now()
            db.commit()
            return post_out(post)

    @router.post("/posts/{post_id}/review")
    def centre_review(post_id: int, request: Request, data: dict = Body(...)):
        """The centre confirms local facts, or asks for changes with a comment."""
        caller = caller_from(request)
        refuse_agent(caller)
        with db_session() as db:
            post = get_post(db, post_id, caller)
            if post.status in LOCKED | {SKIPPED}:
                raise HTTPException(status_code=409, detail="This post can't be changed now.")
            action = data.get("action")
            comment = (data.get("comment") or "").strip()[:MAX_NOTE_LENGTH] or None
            if action == "confirm":
                if post.status in {DRAFT, CHANGES_REQUESTED}:
                    post.status = CENTRE_CONFIRMED
            elif action == "request_changes":
                if not comment:
                    raise HTTPException(status_code=422, detail="Please say what should change.")
                post.status = CHANGES_REQUESTED
                post.approved_by = None
                post.approved_at = None
            else:
                raise HTTPException(status_code=422, detail="Action must be confirm or request_changes.")
            post.centre_comment = comment
            post.updated_at = now()
            db.commit()
            return post_out(post)

    @router.post("/posts/{post_id}/decide")
    def head_office_decision(post_id: int, request: Request, data: dict = Body(...)):
        """Approve, skip, or mark the post as posted by hand in Meta.

        Centre admins approve or skip their own centre's posts (Gem, 21 Dec
        2026). Head office can do the same for every centre. Posts flagged
        needs_head_office (prices, offers, results) and marking by hand stay
        with head office."""
        caller = caller_from(request)
        refuse_agent(caller)
        with db_session() as db:
            post = get_post(db, post_id, caller)
            action = data.get("action")
            if not caller.head_office:
                if action == "mark_scheduled":
                    raise HTTPException(status_code=403, detail="Only head office can do this.")
                if action == "approve" and post.needs_head_office:
                    raise HTTPException(
                        status_code=403,
                        detail="This post mentions prices, offers or results, so head office approves it.",
                    )
            comment = (data.get("comment") or "").strip()[:MAX_NOTE_LENGTH] or None
            if comment:
                post.head_office_comment = comment
            skip_report = None
            moved_from = None
            if action == "approve":
                if post.status in LOCKED | {SKIPPED}:
                    raise HTTPException(status_code=409, detail="This post can't be approved now.")
                if post.status == CHANGES_REQUESTED:
                    raise HTTPException(
                        status_code=409,
                        detail="Changes were asked for. Approve it once Claude has reworked the post.",
                    )
                check_post_media(db, post.center_code, upload_ids_of(post))
                check_repeats(db, post)
                problems = checks_for(db, post)
                blocking = [c for c in problems if c["level"] == BLOCK]
                if not truthy(data.get("confirmed")):
                    blocking += [c for c in problems if c["level"] == CONFIRM]
                if blocking:
                    raise HTTPException(
                        status_code=422,
                        detail={"message": " ".join(c["message"] for c in blocking), "checks": problems},
                    )
                post.status = APPROVED
                post.publish_error = None
                post.approved_by = caller.username
                post.approved_at = now()
                moved_from = None
                if not post.is_reserve and post.scheduled_utc <= now():
                    # Approved after its time: don't post it late in a rush,
                    # move it to the next free evening slot instead.
                    moved_from = post.scheduled_local
                    set_time(db, post, next_free_slot(db, post, now()))
            elif action == "skip":
                if post.status in LOCKED:
                    raise HTTPException(status_code=409, detail="This post is already scheduled.")
                post.status = SKIPPED
                if truthy(data.get("remove_uploads")):
                    skip_report = remove_skipped_uploads(db, post)
            elif action == "mark_scheduled":
                if post.status != APPROVED:
                    raise HTTPException(status_code=409, detail="Only approved posts can be scheduled.")
                check_repeats(db, post)
                post.status = SCHEDULED
                post.scheduled_by = caller.username
                record_media_use(db, post, post.platforms.split(","), now())
            else:
                raise HTTPException(status_code=422, detail="Action must be approve, skip or mark_scheduled.")
            post.updated_at = now()
            db.commit()
            out = post_out(post)
            if skip_report is not None:
                out.update(skip_report)
            if action == "approve" and moved_from:
                out["rescheduled_from"] = moved_from
            return out

    # -- spare posts: this week or later --------------------------------

    def set_time(db, post, value):
        post.time_zone = time_zone_for_centre(db, post.center_code)
        try:
            post.scheduled_utc = parse_local(value, post.time_zone)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        post.scheduled_local = value
        local_day = datetime.strptime(value, "%Y-%m-%dT%H:%M").date()
        post.week_start = local_day - timedelta(days=local_day.weekday())

    def plannable(db, post_id, caller) -> SocialPost:
        post = get_post(db, post_id, caller)
        if post.status in LOCKED | {SKIPPED}:
            raise HTTPException(status_code=409, detail="This post can't be moved now.")
        return post

    @router.post("/posts/{post_id}/plan")
    def plan_post(post_id: int, request: Request, data: dict = Body(...)):
        """Move a post between this week and the spares, or to another time.
        Centre admins (own centre), head office and the drafting agent.
        Approval stays: the post itself doesn't change."""
        caller = caller_from(request)
        with db_session() as db:
            post = plannable(db, post_id, caller)
            if "scheduled_local" in data:
                set_time(db, post, data.get("scheduled_local") or "")
                if post.scheduled_utc <= now():
                    raise HTTPException(status_code=422, detail="Pick a day and time that's still ahead.")
                # The 90-day rule clears a post and its image 90 days after it
                # was drafted, so it must go out a week before that.
                latest = post.created_at + timedelta(days=RETENTION_DAYS - PICK_DAY_MARGIN_DAYS)
                if post.scheduled_utc > latest:
                    last_local = latest.replace(tzinfo=timezone.utc).astimezone(zone(post.time_zone))
                    raise HTTPException(
                        status_code=422,
                        detail=f"Pick a day up to {last_local.strftime('%a %d %b %Y').replace(' 0', ' ')}. "
                        "Posts are cleared 90 days after they're drafted.",
                    )
            if "reserve" in data:
                post.is_reserve = truthy(data.get("reserve"))
            post.updated_at = now()
            db.commit()
            out = post_out(post, storage_factory(), checks_for(db, post))
            # A day can hold more than one post; say so, so the person can
            # move the other one if they want a special day to themselves.
            day = (post.scheduled_local or "")[:10]
            out["same_day"] = [
                {"id": o.id, "scheduled_local": o.scheduled_local}
                for o in db.query(SocialPost).filter(
                    SocialPost.center_code == post.center_code,
                    SocialPost.brand == post.brand,
                    SocialPost.id != post.id,
                    SocialPost.is_reserve.is_(False),
                    SocialPost.status != SKIPPED,
                )
                if (o.scheduled_local or "")[:10] == day
            ] if not post.is_reserve else []
            return out

    @router.post("/posts/{post_id}/swap")
    def swap_posts(post_id: int, request: Request, data: dict = Body(...)):
        """Swap a spare post into this week: the two posts trade their
        times and their spare flag. Same centre only."""
        caller = caller_from(request)
        refuse_agent(caller)
        with db_session() as db:
            first = plannable(db, post_id, caller)
            second = plannable(db, int(data.get("with") or 0), caller)
            if first.id == second.id or first.center_code != second.center_code:
                raise HTTPException(status_code=422, detail="Pick another post from the same centre.")
            a_time, b_time = first.scheduled_local, second.scheduled_local
            a_res, b_res = first.is_reserve, second.is_reserve
            set_time(db, first, b_time)
            set_time(db, second, a_time)
            first.is_reserve, second.is_reserve = b_res, a_res
            first.updated_at = second.updated_at = now()
            db.commit()
            return {"posts": [post_out(first, storage_factory()), post_out(second, storage_factory())]}

    # -- finished asset ---------------------------------------------------

    def agent_may_change(caller, post) -> None:
        if caller.agent and post.status not in {DRAFT, CHANGES_REQUESTED}:
            raise HTTPException(status_code=403, detail="The drafting agent can only change drafts.")

    def save_asset(db, post, key, size, content_type, storage):
        old = post.asset_key
        post.asset_key = key
        post.asset_sha256 = fingerprint(storage, key)
        post.asset_pending_key = None
        post.asset_size_bytes = size
        if content_type in PHOTO_TYPES or content_type in VIDEO_TYPES:
            post.asset_content_type = content_type
        # A new file means a new approval.
        if post.status == APPROVED:
            post.status = CENTRE_CONFIRMED
            post.approved_by = None
            post.approved_at = None
        post.updated_at = now()
        db.commit()
        if old and old != key:
            try:
                storage.delete(old)
            except Exception:
                pass

    @router.post("/posts/{post_id}/asset/start")
    def start_asset(post_id: int, request: Request, data: dict = Body(...)):
        """Head office (or the drafting agent) uploads the finished image or video."""
        caller = caller_from(request)
        require_drafter(caller)
        storage = need_storage()
        content_type = (data.get("content_type") or "").lower()
        ext = PHOTO_TYPES.get(content_type) or VIDEO_TYPES.get(content_type)
        if not ext:
            raise HTTPException(status_code=422, detail="Use a JPG, PNG, WebP, MP4, MOV or WebM file.")
        with db_session() as db:
            post = get_post(db, post_id, caller)
            if post.status in LOCKED:
                raise HTTPException(status_code=409, detail="This post is already scheduled.")
            agent_may_change(caller, post)
            key = f"social/{post.center_code}/posts/{post.id}/{uuid.uuid4().hex}.{ext}"
            post.asset_pending_key = key
            post.asset_content_type = content_type if not post.asset_key else post.asset_content_type
            post.updated_at = now()
            db.commit()
            return {
                "upload_url": storage.upload_link(key, content_type),
                "key": key,
                "content_type": content_type,
                "expires_in": LINK_TTL_SECONDS,
            }

    @router.post("/posts/{post_id}/asset/finish")
    def finish_asset(post_id: int, request: Request, data: dict = Body(...)):
        caller = caller_from(request)
        require_drafter(caller)
        storage = need_storage()
        with db_session() as db:
            post = get_post(db, post_id, caller)
            agent_may_change(caller, post)
            key = data.get("key")
            if not key or key != post.asset_pending_key:
                raise HTTPException(status_code=409, detail="Start the upload again.")
            size = storage.size_of(key)
            if size is None:
                raise HTTPException(status_code=409, detail="The file hasn't arrived yet.")
            content_type = (data.get("content_type") or "").lower()
            is_video = content_type in VIDEO_TYPES or key.rsplit(".", 1)[-1] in VIDEO_TYPES.values()
            limit = MAX_VIDEO_BYTES if is_video else MAX_PHOTO_BYTES
            if size > limit:
                storage.delete(key)
                post.asset_pending_key = None
                db.commit()
                raise HTTPException(status_code=422, detail="That file is too big.")
            save_asset(db, post, key, size, content_type, storage)
            return post_out(post, storage, checks_for(db, post))

    # The drafting agent runs where the bucket's own address may be blocked,
    # so it can also fetch uploads and send finished files through Gem AI.

    @router.get("/uploads/{upload_id}/file")
    def upload_file(upload_id: int, request: Request):
        """Head office or the drafting agent: the uploaded file itself."""
        caller = caller_from(request)
        require_drafter(caller)
        storage = need_storage()
        with db_session() as db:
            upload = get_upload(db, upload_id, caller)
            if upload.status not in {RECEIVED, USED}:
                raise HTTPException(status_code=409, detail="This file can't be used.")
            key, content_type = upload.object_key, upload.content_type
        return StreamingResponse(storage.read_chunks(key), media_type=content_type)

    @router.post("/posts/{post_id}/asset/file")
    def upload_asset_file(
        post_id: int,
        request: Request,
        file: UploadFile = File(...),
        content_type: str = Form(""),
    ):
        """Head office or the drafting agent sends the finished file through Gem AI."""
        caller = caller_from(request)
        require_drafter(caller)
        storage = need_storage()
        content_type = (content_type or file.content_type or "").lower()
        ext = PHOTO_TYPES.get(content_type) or VIDEO_TYPES.get(content_type)
        if not ext:
            raise HTTPException(status_code=422, detail="Use a JPG, PNG, WebP, MP4, MOV or WebM file.")
        file.file.seek(0, os.SEEK_END)
        size = file.file.tell()
        file.file.seek(0)
        limit = MAX_VIDEO_BYTES if content_type in VIDEO_TYPES else MAX_PHOTO_BYTES
        if size == 0 or size > limit:
            raise HTTPException(status_code=422, detail="That file is empty or too big.")
        with db_session() as db:
            post = get_post(db, post_id, caller)
            if post.status in LOCKED:
                raise HTTPException(status_code=409, detail="This post is already scheduled.")
            agent_may_change(caller, post)
            key = f"social/{post.center_code}/posts/{post.id}/{uuid.uuid4().hex}.{ext}"
            storage.write(key, file.file, content_type)
            save_asset(db, post, key, size, content_type, storage)
            return post_out(post, storage, checks_for(db, post))

    # -- upkeep -----------------------------------------------------------

    @router.get("/meta/status")
    def meta_connection(request: Request):
        """Head office (and the drafting agent): which Pages and Instagram
        accounts the posting key reaches. Never returns the key."""
        caller = caller_from(request)
        require_drafter(caller)
        return meta_status_factory()

    @router.post("/maintenance/publish-due")
    def publish_now(request: Request):
        """Head office: publish approved posts whose time has come, now
        instead of at the next scheduled check."""
        caller = caller_from(request)
        require_head_office(caller)
        if not auto_publish_on():
            raise HTTPException(status_code=409, detail="Publishing is switched off (SOCIAL_AUTO_PUBLISH).")
        job = publish_job or (lambda: run_publish_job(session_factory, storage_factory, list_centres, now))
        return {"results": job()}

    @router.post("/maintenance/remove-old-unused")
    def remove_old_unused(request: Request):
        """Run the 90-day rule now (it also runs daily)."""
        caller = caller_from(request)
        require_head_office(caller)
        storage = need_storage()
        with db_session() as db:
            return purge_old(db, storage, now())

    return router


def purge_old(db: Session, storage: Storage, now_utc: datetime) -> dict:
    """The 90-day rule (Gem, 21 Dec 2026): anything older than RETENTION_DAYS
    is out of context, used or not.

    * Uploads: the file is deleted and the upload marked removed.
    * Posts not yet published (drafts, spares, approved but not out): skipped,
      and their finished file deleted.
    * Published or skipped posts: their finished file is deleted; the record
      (caption, date, which Page) stays, and so does the media register.
    """
    cutoff = now_utc - timedelta(days=RETENTION_DAYS)
    removed_uploads = 0
    for upload in db.query(SocialUpload).filter(
        SocialUpload.status != REMOVED,
        SocialUpload.created_at < cutoff,
    ).all():
        try:
            storage.delete(upload.object_key)
        except Exception as exc:
            print(f"[SOCIAL] could not delete {upload.object_key}: {exc}")
            continue
        upload.status = REMOVED
        upload.removed_at = now_utc
        removed_uploads += 1
    skipped_posts = 0
    cleared_files = 0
    for post in db.query(SocialPost).filter(SocialPost.created_at < cutoff).all():
        if post.status not in LOCKED | {SKIPPED}:
            post.status = SKIPPED
            post.head_office_comment = "Older than 90 days, so it was skipped."
            post.updated_at = now_utc
            skipped_posts += 1
        if post.status == PUBLISHING:
            continue
        if post.asset_key:
            try:
                storage.delete(post.asset_key)
            except Exception as exc:
                print(f"[SOCIAL] could not delete {post.asset_key}: {exc}")
                continue
            post.asset_key = None
            cleared_files += 1
    db.commit()
    return {"removed": removed_uploads, "posts_skipped": skipped_posts, "finished_files_removed": cleared_files}


def purge_unused(db: Session, storage: Storage, now_utc: datetime) -> int:
    """Kept for older callers: runs the 90-day rule, returns uploads removed."""
    return purge_old(db, storage, now_utc)["removed"]


def run_purge_job(session_factory, storage_factory=None, now=utcnow) -> dict:
    """Daily: the 90-day rule (see purge_old)."""
    storage = (storage_factory or storage_from_env)()
    if storage is None:
        return {"removed": 0, "posts_skipped": 0, "finished_files_removed": 0}
    db = session_factory()
    try:
        return purge_old(db, storage, now())
    finally:
        db.close()
