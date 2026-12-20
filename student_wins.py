"""
"Share a student win" for franchisees and centre staff in the Gem AI admin.

A logged-in centre admin or teacher fills in the form in the Gem AI portal
(gemai.gemkidsacademy.com.au/admin). This module:

1. saves the win as a *pending* Achievement (post type ``gk_achievement``)
   on the Gem Kids website through the WordPress REST API, with the photo
   as its featured image, so head office can check it and press Publish;
2. emails head office ("New student win to approve: <student>, <centre>")
   with a link to the pending Achievement.

If the website can't be reached, the email still goes out with every
detail (and the photo attached), so no win is lost.

Railway variables
-----------------
WP_USERNAME               WordPress user that owns the application password
                          (Editor role is enough).
WP_APP_PASSWORD           Its application password (Users > Profile >
                          Application Passwords). Spaces are fine.
WP_BASE_URL               Optional. Defaults to https://gemkidsacademy.com.au
STUDENT_WIN_NOTIFY_EMAIL  Optional. Defaults to info@gemkidsacademy.com.au

The endpoints need a valid admin or teacher login token whenever
AUTH_TOKEN_SECRET is set, whatever AUTH_MODE says, because they write to
the public website.
"""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import requests
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

import auth

PROGRAMS = [
    "Abacus",
    "English and Maths tutoring",
    "NAPLAN",
    "OC preparation",
    "Selective preparation",
    "Robotics and coding",
    "Game design and Python",
    "3D design and printing",
    "Web design",
    "Neuroscience",
    "Holiday camps",
    "Other",
]

MAX_PHOTO_BYTES = 8 * 1024 * 1024
ALLOWED_PHOTO_TYPES = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
}
ALLOWED_LOGIN_KINDS = {"admin", "teacher"}

# Longest value accepted for each text field.
MAX_LENGTHS = {
    "submitter_name": 100,
    "submitter_email": 200,
    "student_first_name": 60,
    "school_year": 30,
    "when": 30,
    "achievement": 200,
}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
REQUEST_TIMEOUT = 30


def wp_base_url() -> str:
    return os.getenv("WP_BASE_URL", "https://gemkidsacademy.com.au").strip().rstrip("/")


def notify_email() -> str:
    return os.getenv("STUDENT_WIN_NOTIFY_EMAIL", "info@gemkidsacademy.com.au").strip()


# ---------------------------------------------------------------------------
# WordPress
# ---------------------------------------------------------------------------


class WordPressError(Exception):
    pass


class WordPressClient:
    def __init__(
        self,
        base_url: str,
        username: Optional[str] = None,
        app_password: Optional[str] = None,
        session=None,
    ):
        self.base_url = base_url.rstrip("/")
        self.username = (username or "").strip()
        # WordPress shows application passwords in groups of four; the
        # spaces are optional when signing in.
        self.app_password = (app_password or "").replace(" ", "").strip()
        self.session = session or requests.Session()

    @property
    def can_write(self) -> bool:
        return bool(self.username and self.app_password)

    def _url(self, path: str) -> str:
        return f"{self.base_url}/wp-json/wp/v2/{path.lstrip('/')}"

    def _auth(self):
        return (self.username, self.app_password)

    @staticmethod
    def _check(response, action: str):
        if response.status_code >= 300:
            try:
                detail = response.json().get("message") or response.text
            except ValueError:
                detail = response.text
            raise WordPressError(f"{action} failed ({response.status_code}): {str(detail)[:200]}")
        return response.json()

    def list_centres(self) -> List[dict]:
        """Centre pages on the website, as [{"id": 5692, "name": "Marsden Park"}]."""
        response = self.session.get(
            self._url("gk_centre"),
            params={"per_page": 100, "_fields": "id,title", "orderby": "title", "order": "asc"},
            timeout=REQUEST_TIMEOUT,
        )
        rows = self._check(response, "Loading centres")
        centres = []
        for row in rows:
            name = html.unescape(((row.get("title") or {}).get("rendered") or "")).strip()
            if row.get("id") and name:
                centres.append({"id": int(row["id"]), "name": name})
        return centres

    def upload_photo(self, filename: str, content_type: str, data: bytes) -> int:
        response = self.session.post(
            self._url("media"),
            data=data,
            headers={
                "Content-Type": content_type,
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
            auth=self._auth(),
            timeout=REQUEST_TIMEOUT * 2,
        )
        return int(self._check(response, "Uploading the photo")["id"])

    def create_achievement(self, payload: dict) -> dict:
        response = self.session.post(
            self._url("gk_achievement"),
            json=payload,
            auth=self._auth(),
            timeout=REQUEST_TIMEOUT,
        )
        body = self._check(response, "Saving the achievement")
        post_id = int(body["id"])
        return {
            "id": post_id,
            "edit_url": f"{self.base_url}/wp-admin/post.php?post={post_id}&action=edit",
        }


def wordpress_client_from_env() -> WordPressClient:
    return WordPressClient(
        wp_base_url(),
        os.getenv("WP_USERNAME"),
        os.getenv("WP_APP_PASSWORD"),
    )


# ---------------------------------------------------------------------------
# Form checks and formatting
# ---------------------------------------------------------------------------


@dataclass
class StudentWin:
    submitter_name: str
    submitter_email: str
    centre_id: int
    program: str
    student_first_name: str
    school_year: str
    when: str
    achievement: str
    consent: bool


def _clean(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _is_true(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def validate_submission(fields: dict, centre_ids) -> Tuple[Optional[StudentWin], List[str]]:
    """Check the form. Returns (win, []) or (None, [error, ...])."""
    errors = []
    values = {key: _clean(fields.get(key)) for key in MAX_LENGTHS}

    required = {
        "submitter_name": "Your name",
        "submitter_email": "Your email",
        "student_first_name": "Student's first name",
        "achievement": "What did they achieve",
    }
    for key, label in required.items():
        if not values[key]:
            errors.append(f"{label} is required.")
    for key, limit in MAX_LENGTHS.items():
        if len(values[key]) > limit:
            errors.append(f"{key.replace('_', ' ').capitalize()} must be {limit} characters or fewer.")

    if values["submitter_email"] and not EMAIL_RE.match(values["submitter_email"]):
        errors.append("Your email doesn't look like an email address.")

    program = _clean(fields.get("program"))
    if program not in PROGRAMS:
        errors.append("Please choose a program.")

    centre_id = None
    try:
        centre_id = int(str(fields.get("centre_id") or "").strip())
    except ValueError:
        pass
    if centre_id is None or centre_id not in set(centre_ids):
        errors.append("Please choose a centre.")

    consent = _is_true(fields.get("consent"))
    if not consent:
        errors.append("Please confirm the parent agrees to the win being shared.")

    if errors:
        return None, errors
    return (
        StudentWin(
            submitter_name=values["submitter_name"],
            submitter_email=values["submitter_email"],
            centre_id=centre_id,
            program=program,
            student_first_name=values["student_first_name"],
            school_year=values["school_year"],
            when=values["when"],
            achievement=values["achievement"],
            consent=True,
        ),
        [],
    )


def format_school_year(school_year: str) -> str:
    """'6' -> 'Year 6'; 'Year 6', 'Kindy' and 'Yr 6' stay as typed."""
    value = _clean(school_year)
    if re.fullmatch(r"\d{1,2}", value):
        return f"Year {value}"
    return value


def student_label(win: StudentWin) -> str:
    year = format_school_year(win.school_year)
    return f"{win.student_first_name}, {year}" if year else win.student_first_name


def build_achievement_payload(win: StudentWin, current_year: int, photo_id: Optional[int] = None) -> dict:
    payload = {
        "title": win.achievement,
        "status": "pending",
        "meta": {
            "gk_student": student_label(win),
            "gk_program": win.program,
            "gk_centre_id": str(win.centre_id),
            "gk_when": win.when or str(current_year),
        },
    }
    if photo_id:
        payload["featured_media"] = photo_id
    return payload


def check_photo(filename: str, content_type: str, data: bytes) -> Tuple[Optional[str], Optional[str]]:
    """Returns (safe_filename, error). Checks size, type and the file's real contents."""
    if len(data) > MAX_PHOTO_BYTES:
        return None, "The photo must be 8 MB or smaller."
    detected = None
    if data[:3] == b"\xff\xd8\xff":
        detected = "image/jpeg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        detected = "image/png"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        detected = "image/webp"
    if detected is None or (content_type and content_type.lower() not in (detected, "image/jpg")):
        return None, "The photo must be a JPG, PNG or WebP image."
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", os.path.splitext(filename or "")[0]).strip("-")[:60]
    return f"{stem or 'student-win'}.{ALLOWED_PHOTO_TYPES[detected]}", None


def build_email(
    win: StudentWin,
    centre_name: str,
    current_year: int,
    login_username: str,
    achievement: Optional[dict],
    problems: List[str],
) -> Tuple[str, str]:
    """Subject and HTML body for the head office email."""
    e = lambda value: html.escape(str(value or ""))  # noqa: E731
    subject = f"New student win to approve: {win.student_first_name}, {centre_name}"
    rows = [
        ("Sent by", f"{win.submitter_name} ({win.submitter_email}), Gem AI login: {login_username}"),
        ("Centre", centre_name),
        ("Program", win.program),
        ("Student", student_label(win)),
        ("When", win.when or str(current_year)),
        ("What they achieved", win.achievement),
        ("Parent consent", "Confirmed by the sender"),
    ]
    table = "".join(
        f"<tr><td style='padding:4px 12px 4px 0;'><strong>{e(k)}</strong></td><td>{e(v)}</td></tr>"
        for k, v in rows
    )
    if achievement:
        action = (
            f"<p>It is saved as a <strong>pending Achievement</strong> on the website. "
            f"<a href='{e(achievement['edit_url'])}'>Open it in WordPress</a>, check the details "
            f"and consent, use first name plus initial only (for example \"Aanya P., Year 6\"), "
            f"then click Publish.</p>"
        )
    else:
        action = (
            "<p><strong>This win could not be saved to the website automatically.</strong> "
            "Please add it under Achievements in WordPress.</p>"
        )
    issues = "".join(f"<li>{e(p)}</li>" for p in problems)
    issues_html = f"<p>Problems:</p><ul>{issues}</ul>" if issues else ""
    body = (
        "<div style='font-family:Arial,sans-serif;font-size:14px;'>"
        "<p>A new student win was sent from the Gem AI admin.</p>"
        f"<table>{table}</table>{action}{issues_html}</div>"
    )
    return subject, body


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _name_key(name: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def match_centre(centres: List[dict], centre_name: Optional[str]) -> Optional[int]:
    """The website centre whose name matches the login's centre (Center.center_name)."""
    key = _name_key(centre_name)
    if not key:
        return None
    for centre in centres:
        if _name_key(centre["name"]) == key:
            return centre["id"]
    for centre in centres:
        other = _name_key(centre["name"])
        if other and (other in key or key in other):
            return centre["id"]
    return None


def require_staff_login(request: Request) -> dict:
    """The caller's token claims. Admins and teachers only.

    While AUTH_TOKEN_SECRET is unset no logins carry tokens, so (as for the
    rest of the backend) the check is skipped.
    """
    if not auth._secret():
        return {}
    claims = auth.decode_token(auth._token_from_scope(request.scope))
    if not claims:
        raise HTTPException(status_code=401, detail="Please log in again.")
    if claims.get("kind") not in ALLOWED_LOGIN_KINDS:
        raise HTTPException(status_code=403, detail="Only centre admins and teachers can share student wins.")
    return claims


# send_email(to, subject, html, reply_to, attachments) -> None; raises on failure.
# attachments: list of (filename, content_type, bytes).
SendEmail = Callable[[str, str, str, Optional[str], list], None]


def create_router(
    send_email: SendEmail,
    current_year_for_centre: Callable[[Optional[str]], int],
    wp_client_factory: Callable[[], WordPressClient] = wordpress_client_from_env,
    centre_name_for_code: Callable[[Optional[str]], Optional[str]] = lambda code: None,
) -> APIRouter:
    router = APIRouter()

    def load_centres(client: WordPressClient) -> List[dict]:
        try:
            return client.list_centres()
        except (WordPressError, requests.RequestException) as exc:
            print(f"[STUDENT WINS] could not load centres: {exc}")
            raise HTTPException(
                status_code=502,
                detail="Couldn't load the centre list from the website. Please try again shortly.",
            )

    @router.get("/student-wins/options")
    def student_win_options(request: Request):
        claims = require_staff_login(request)
        centres = load_centres(wp_client_factory())
        return {
            "programs": PROGRAMS,
            "centres": centres,
            "default_centre_id": match_centre(
                centres, centre_name_for_code(claims.get("center_code"))
            ),
        }

    @router.post("/student-wins")
    async def submit_student_win(
        request: Request,
        submitter_name: str = Form(""),
        submitter_email: str = Form(""),
        centre_id: str = Form(""),
        program: str = Form(""),
        student_first_name: str = Form(""),
        school_year: str = Form(""),
        when: str = Form(""),
        achievement: str = Form(""),
        consent: str = Form(""),
        photo: Optional[UploadFile] = File(None),
    ):
        claims = require_staff_login(request)
        client = wp_client_factory()
        centres = load_centres(client)
        centre_names = {c["id"]: c["name"] for c in centres}

        win, errors = validate_submission(
            {
                "submitter_name": submitter_name,
                "submitter_email": submitter_email,
                "centre_id": centre_id,
                "program": program,
                "student_first_name": student_first_name,
                "school_year": school_year,
                "when": when,
                "achievement": achievement,
                "consent": consent,
            },
            centre_names.keys(),
        )

        photo_file = None
        if photo is not None and photo.filename:
            data = await photo.read(MAX_PHOTO_BYTES + 1)
            safe_name, photo_error = check_photo(photo.filename, photo.content_type or "", data)
            if photo_error:
                errors.append(photo_error)
            else:
                photo_file = (safe_name, _detected_type(safe_name), data)

        if errors:
            raise HTTPException(status_code=422, detail=" ".join(errors))

        year = current_year_for_centre(claims.get("center_code"))
        problems: List[str] = []
        saved = None
        photo_saved = False

        if not client.can_write:
            problems.append("WP_USERNAME / WP_APP_PASSWORD are not set on the backend.")
        else:
            photo_id = None
            if photo_file:
                try:
                    photo_id = client.upload_photo(*photo_file)
                    photo_saved = True
                except (WordPressError, requests.RequestException) as exc:
                    problems.append(f"Photo not uploaded: {exc}. It is attached to this email.")
            try:
                saved = client.create_achievement(build_achievement_payload(win, year, photo_id))
            except (WordPressError, requests.RequestException) as exc:
                problems.append(f"Achievement not saved: {exc}")

        attachments = [photo_file] if photo_file and not photo_saved else []
        subject, body = build_email(
            win,
            centre_names[win.centre_id],
            year,
            claims.get("sub") or "unknown",
            saved,
            problems,
        )
        emailed = True
        try:
            send_email(notify_email(), subject, body, win.submitter_email, attachments)
        except Exception as exc:  # noqa: BLE001 - any email failure
            emailed = False
            print(f"[STUDENT WINS] email failed: {exc}")

        for problem in problems:
            print(f"[STUDENT WINS] {problem}")

        if not saved and not emailed:
            raise HTTPException(
                status_code=502,
                detail="Sorry, the win couldn't be sent. Please try again, or email it to head office.",
            )
        return {
            "status": "success",
            "saved_to_website": bool(saved),
            "emailed": emailed,
            "message": "Thank you! Gem Kids will check this win and add it to the website soon.",
        }

    return router


def _detected_type(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1]
    return {v: k for k, v in ALLOWED_PHOTO_TYPES.items()}[ext]
