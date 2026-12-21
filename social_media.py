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

import json
import os
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Callable, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Body, HTTPException, Query, Request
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
UNUSED_RETENTION_DAYS = 90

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
SCHEDULED = "scheduled"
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

    def view_link(self, key: str) -> str: ...

    def size_of(self, key: str) -> Optional[int]: ...

    def delete(self, key: str) -> None: ...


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

    def view_link(self, key):
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=LINK_TTL_SECONDS,
        )

    def size_of(self, key):
        try:
            return int(self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"])
        except Exception:
            return None

    def delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=key)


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

    def can_see(self, center_code: str) -> bool:
        return self.head_office or (bool(self.center_code) and self.center_code == center_code)


def head_office_usernames() -> set:
    return {
        u.strip().lower()
        for u in os.getenv("SOCIAL_HEAD_OFFICE_USERNAMES", "").split(",")
        if u.strip()
    }


def caller_from(request: Request) -> Caller:
    if not auth._secret():
        raise HTTPException(
            status_code=503,
            detail="Social media uploads are switched off until Gem AI login checks are on.",
        )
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


def pick_centre(caller: Caller, requested: Optional[str]) -> str:
    """Centre admins always get their own centre; head office must name one."""
    if caller.head_office:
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


def post_out(p: SocialPost) -> dict:
    return {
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
    }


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


def create_router(
    session_factory: Callable[[], Session],
    time_zone_for_centre: Callable[[Session, str], str],
    list_centres: Callable[[Session], List[dict]],
    storage_factory: Callable[[], Optional[Storage]] = storage_from_env,
    now: Callable[[], datetime] = utcnow,
    meta_status_factory: Callable[[], dict] = lambda: meta_status(meta_token()),
) -> APIRouter:
    """list_centres(db) -> [{"center_code", "center_name"}]."""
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

    def check_repeats(db, post: SocialPost) -> None:
        """No file twice on the same Page (centre + brand) and platform."""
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

    # -- overview ---------------------------------------------------------

    @router.get("/summary")
    def summary(request: Request, center_code: Optional[str] = Query(None)):
        caller = caller_from(request)
        with db_session() as db:
            centres = list_centres(db)
            if caller.head_office and not center_code:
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
                "head_office": caller.head_office,
                "centres": centres if caller.head_office else [c for c in centres if c.get("center_code") == code],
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

    @router.delete("/uploads/{upload_id}")
    def delete_upload(upload_id: int, request: Request):
        """Centre admins may delete unused uploads; head office may take down any.

        Taking down a used file also pulls it from posts not yet published
        by Meta (they go back to draft)."""
        caller = caller_from(request)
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
            for post in db.query(SocialPost).filter(
                SocialPost.center_code == upload.center_code,
                SocialPost.status != SKIPPED,
            ):
                ids = upload_ids_of(post)
                if upload.id in ids:
                    post.upload_ids = json.dumps([i for i in ids if i != upload.id])
                    post.status = DRAFT
                    post.head_office_comment = "A file was taken down; please check this post."
                    post.updated_at = now()
                    affected.append(post.id)
            db.commit()
            return {"removed": True, "posts_returned_to_draft": affected}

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
            if caller.head_office and not center_code:
                pass
            else:
                q = q.filter(SocialPost.center_code == pick_centre(caller, center_code))
            if week_start:
                try:
                    q = q.filter(SocialPost.week_start == date.fromisoformat(week_start))
                except ValueError:
                    raise HTTPException(status_code=400, detail="week_start must be YYYY-MM-DD.")
            posts = q.order_by(SocialPost.scheduled_utc).limit(500).all()
            return {"posts": [post_out(p) for p in posts]}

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
        """Head office (or the Claude agent using a head office login) drafts a post."""
        caller = caller_from(request)
        require_head_office(caller)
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
        """Head office edits a post. Any edit sends it back to the centre to check."""
        caller = caller_from(request)
        require_head_office(caller)
        with db_session() as db:
            post = get_post(db, post_id, caller)
            if post.status == SCHEDULED:
                raise HTTPException(status_code=409, detail="This post is already scheduled.")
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
        with db_session() as db:
            post = get_post(db, post_id, caller)
            if post.status in {SCHEDULED, SKIPPED}:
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
        """Head office approves, skips, or marks the post as scheduled in Meta."""
        caller = caller_from(request)
        require_head_office(caller)
        with db_session() as db:
            post = get_post(db, post_id, caller)
            action = data.get("action")
            comment = (data.get("comment") or "").strip()[:MAX_NOTE_LENGTH] or None
            if comment:
                post.head_office_comment = comment
            if action == "approve":
                if post.status in {SCHEDULED, SKIPPED}:
                    raise HTTPException(status_code=409, detail="This post can't be approved now.")
                check_post_media(db, post.center_code, upload_ids_of(post))
                check_repeats(db, post)
                post.status = APPROVED
                post.approved_by = caller.username
                post.approved_at = now()
            elif action == "skip":
                if post.status == SCHEDULED:
                    raise HTTPException(status_code=409, detail="This post is already scheduled.")
                post.status = SKIPPED
            elif action == "mark_scheduled":
                if post.status != APPROVED:
                    raise HTTPException(status_code=409, detail="Only approved posts can be scheduled.")
                check_repeats(db, post)
                post.status = SCHEDULED
                post.scheduled_by = caller.username
                for upload_id in upload_ids_of(post):
                    upload = db.query(SocialUpload).filter(SocialUpload.id == upload_id).first()
                    if upload:
                        upload.status = USED
                    for platform in post.platforms.split(","):
                        db.add(
                            SocialMediaUse(
                                upload_id=upload_id,
                                post_id=post.id,
                                center_code=post.center_code,
                                brand=post.brand,
                                platform=platform,
                                used_at=now(),
                            )
                        )
            else:
                raise HTTPException(status_code=422, detail="Action must be approve, skip or mark_scheduled.")
            post.updated_at = now()
            db.commit()
            return post_out(post)

    # -- upkeep -----------------------------------------------------------

    @router.get("/meta/status")
    def meta_connection(request: Request):
        """Head office: which Pages and Instagram accounts the posting key reaches."""
        caller = caller_from(request)
        require_head_office(caller)
        return meta_status_factory()

    @router.post("/maintenance/remove-old-unused")
    def remove_old_unused(request: Request):
        """Delete files never used in a post after UNUSED_RETENTION_DAYS."""
        caller = caller_from(request)
        require_head_office(caller)
        storage = need_storage()
        with db_session() as db:
            return {"removed": purge_unused(db, storage, now())}

    return router


def purge_unused(db: Session, storage: Storage, now_utc: datetime) -> int:
    cutoff = now_utc - timedelta(days=UNUSED_RETENTION_DAYS)
    old = (
        db.query(SocialUpload)
        .filter(
            SocialUpload.status.in_([RECEIVED, HELD, UPLOADING]),
            SocialUpload.created_at < cutoff,
        )
        .all()
    )
    for upload in old:
        try:
            storage.delete(upload.object_key)
        except Exception as exc:
            print(f"[SOCIAL] could not delete {upload.object_key}: {exc}")
            continue
        upload.status = REMOVED
        upload.removed_at = now_utc
    db.commit()
    return len(old)
