"""The Gem AI health dashboard, for super admins only.

Every 6 hours (and when a super admin presses "Check now") it checks the AI
models, the services Gem AI depends on, its websites and its software, saves
the result, and works out what needs attention. The page is /admin/health in
the unified-parent-url repository.

Emails are off until a super admin turns them on from the page.
"""
import html
import json
import os
import socket
import ssl
import threading
import time
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text, text
from sqlalchemy.orm import declarative_base

import quiz_generator
import switch_off_dates as dates
from service_health import CRITICAL, OFF, OK, WARNING, backend_report, finding, run_together

HealthBase = declarative_base()

CHATBOT_URL = "https://krishbackend-production-9603.up.railway.app"
WEBSITES = {
    "Gem AI portal": ["gemai.gemkidsacademy.com.au", "gemai.gemkidsacademy.com"],
    "Exam site": ["exam.gemkidsacademy.com.au", "exam.gemkidsacademy.com"],
    "Student chatbot": ["chatbot.gemkidsacademy.com.au", "chatbot.gemkidsacademy.com"],
    "Gamified quiz": ["gamifiedquiz.gemkidsacademy.com.au", "gamifiedquiz.gemkidsacademy.com"],
    "Homework support": ["homework.gemkidsacademy.com.au"],
    "Leaderboard": ["leaderboard.gemkidsacademy.com.au"],
    "Main website": ["gemkidsacademy.com.au"],
}
BACKENDS = {"main": "Main backend", "chatbot": "Chatbot backend"}
MODEL_USES = {
    "main": "Writing marks, homework, AI explanations and quizzes",
    "chatbot": "Chatbot answers",
}

KEEP_DAYS = 90
HISTORY_DAYS = 14
URGENT_DAYS = 30
SOON_DAYS = 90


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class HealthRun(HealthBase):
    __tablename__ = "health_runs"

    id = Column(Integer, primary_key=True)
    ran_at = Column(DateTime, nullable=False, index=True)  # UTC
    seconds = Column(Integer, nullable=False)
    checks = Column(Text, nullable=False)  # JSON list
    dates_read = Column(Boolean, nullable=False)  # OpenAI's list was readable


class HealthSettings(HealthBase):
    __tablename__ = "health_settings"

    id = Column(Integer, primary_key=True)  # always 1
    email_alerts = Column(Boolean, nullable=False, default=False)
    email = Column(String, nullable=True)
    emailed = Column(Text, nullable=False, default="[]")  # ids already emailed
    # OpenAI's switch-off list as last read from its page, and when (UTC).
    openai_dates = Column(Text, nullable=True)
    openai_dates_read_at = Column(DateTime, nullable=True)


class EmailAlerts(BaseModel):
    on: bool
    email: EmailStr | None = None  # the admin's own address if left out


def check(key, group, name, used_for, result, date=None):
    return {"id": key, "group": group, "name": name, "used_for": used_for,
            "date": date, **result}


# ---------------------------------------------------------------------------
# Single checks
# ---------------------------------------------------------------------------

def check_model(model, switch_off, today):
    """An AI model in use: still offered, and for how long."""
    name, backup = model["name"], model["backup"]
    left = dates.days_until(switch_off, today) if switch_off else None
    if backup:
        # Losing a backup breaks nothing while the main model works.
        if left is not None and left <= SOON_DAYS:
            when = "has been switched off" if left < 0 else f"is switched off in {left} days"
            return finding(WARNING, f"This backup {when}. The main model is not affected.",
                           "Remove or replace the backup in the code.")
        return finding(OK, "Backup only, used if the main model is refused.")
    if left is not None and left < 0:
        return finding(CRITICAL, "OpenAI has switched this model off.",
                       "Move to a newer model now.")
    if model.get("offered") is False:
        return finding(CRITICAL, "OpenAI no longer offers this model to Gem AI's account.",
                       "Move to a newer model now.")
    if left is not None:
        status = CRITICAL if left <= URGENT_DAYS else WARNING if left <= SOON_DAYS else OK
        return finding(status, f"OpenAI switches this model off in {left} days.",
                       "Move to a newer model before then.")
    if model.get("offered") is None:
        return finding(WARNING, "No switch-off date announced, but OpenAI's list of available "
                       "models couldn't be read.", "Check again later.")
    return finding(OK, "Available, with no switch-off date announced.")


def check_software(end_of_support, version, today):
    """Old software keeps running, so this is never more than a warning."""
    if not version:
        return finding(OFF, "Not used here."), None
    day = end_of_support.get(".".join(version.split(".")[:2])) or end_of_support.get(
        version.split(".")[0])
    if not day:
        return finding(OK, f"Version {version}. No end date known."), None
    left = dates.days_until(day, today)
    if left < 0:
        return finding(WARNING, f"Version {version} no longer gets security fixes.",
                       "Plan an upgrade. Nothing stops working today."), day
    return finding(WARNING if left <= SOON_DAYS else OK,
                   f"Version {version} gets security fixes for {left} more days.",
                   "Plan an upgrade." if left <= SOON_DAYS else None), day


def certificate_days(host):
    with socket.create_connection((host, 443), timeout=10) as raw:
        with ssl.create_default_context().wrap_socket(raw, server_hostname=host) as secure:
            ends = ssl.cert_time_to_seconds(secure.getpeercert()["notAfter"])
    return int((ends - time.time()) // 86400)


def _get(url, timeout=15, **options):
    import requests

    headers = {"User-Agent": "GemAI-Health-Check", **options.pop("headers", {})}
    return requests.get(url, timeout=timeout, headers=headers, **options)


def _twice(attempt, pause=3):
    """A second try, so that a moment's hiccup isn't reported as a problem."""
    try:
        return attempt()
    except Exception:
        time.sleep(pause)
        return attempt()


def blocked_by_wordfence(response):
    """Wordfence, the main website's firewall, turns visitors away with the
    same 503 code as a site that is down, but says so on the page."""
    page = response.text.lower()
    return response.status_code in (403, 503) and (
        "wordfence" in page or "access to this site has been limited" in page)


def _answers(elsewhere):
    """When a site is really down, asking it another way breaks too."""
    try:
        return bool(elsewhere and elsewhere())
    except Exception:
        return False


def check_website(hosts, get=_get, days_left=certificate_days, pause=3, answers_elsewhere=None):
    """answers_elsewhere: asks the same site another way, for a site that may
    turn this server away while it works for everyone else."""
    lowest, turned_away = None, None
    for host in hosts:
        try:
            response = _twice(lambda: get(f"https://{host}/"), pause)
            if response.status_code >= 500:
                time.sleep(pause)
                response = get(f"https://{host}/")
            left = _twice(lambda: days_left(host), pause)
        except Exception as error:
            if "SSL" in type(error).__name__:  # from ssl or from requests
                return finding(CRITICAL, f"{host} has a security certificate problem.",
                               "Check the address in Railway (Settings, Networking).")
            why = ("took too long to answer" if "Timeout" in type(error).__name__
                   else "didn't accept the connection")
            print(f"[HEALTH] {host} {why}: {type(error).__name__}")
            if _answers(answers_elsewhere):
                turned_away = finding(
                    WARNING, f"{host} is up, but {why} when Gem AI's server opened its front page.",
                    "Open it yourself to be sure. If it's slow, tell the host it runs on.")
                continue
            return finding(CRITICAL, f"{host} {why} when Gem AI's server tried it.",
                           "Open it yourself. If it's down, check the host it runs on.")
        status = response.status_code
        if status >= 400:
            if blocked_by_wordfence(response):
                turned_away = finding(
                    WARNING, f"{host} is up, but its Wordfence firewall blocked Gem AI's server.",
                    "In WordPress, see Wordfence, Tools, Live Traffic for the reason. The "
                    "public chatbot reads this site too, so it may use older information.")
            elif _answers(answers_elsewhere):
                turned_away = finding(
                    WARNING, f"{host} is up, but answered Gem AI's server with error {status}.",
                    "Open it yourself to be sure. Its firewall may be blocking Gem AI's server.")
            else:
                return finding(CRITICAL, f"{host} answered with error {status}.",
                               "Open it yourself. If it's down, check the host it runs on.")
        lowest = left if lowest is None else min(lowest, left)
    if lowest is None:  # no address could be read
        return turned_away
    detail = f"Opens. Its security certificate has {lowest} days left."
    if lowest < 14:
        # They renew by themselves about a month before the end.
        return finding(CRITICAL if lowest < 5 else WARNING, detail,
                       "It should have renewed by itself. Check the address where it's hosted.")
    return turned_away or finding(OK, detail)


def check_sendgrid(key, get=_get):
    if not key:
        return finding(CRITICAL, "The SendGrid key isn't set, so no emails are sent.",
                       "Set SENDGRID_API_KEY in Railway.")
    headers = {"Authorization": f"Bearer {key}"}
    response = get("https://api.sendgrid.com/v3/scopes", headers=headers)
    if response.status_code in (401, 403):
        return finding(CRITICAL, "SendGrid refused Gem AI's key, so no emails are sent.",
                       "Make a new key in SendGrid and set it in Railway.")
    if response.status_code >= 400:
        return finding(WARNING, f"SendGrid answered with error {response.status_code}.",
                       "Usually passes by itself. Check again later.")
    if "mail.send" not in response.json().get("scopes", []):
        return finding(CRITICAL, "Gem AI's SendGrid key isn't allowed to send emails.",
                       "Allow Mail Send for the key in SendGrid.")
    credits = get("https://api.sendgrid.com/v3/user/credits", headers=headers)
    if credits.status_code == 200:
        left, total = credits.json().get("remain"), credits.json().get("total")
        if total and left is not None:
            detail = f"Ready to send. {left:,} of {total:,} emails left in this period."
            if left <= total * 0.1:
                return finding(CRITICAL if left <= 0 else WARNING, detail,
                               "Raise the SendGrid plan, or wait for the next period.")
            return finding(OK, detail)
    return finding(OK, "Ready to send.")


def check_wordpress(client, get=_get):
    """The login that saves student wins on the website."""
    if not client.can_write:
        return finding(OFF, "Not set up: student wins aren't sent to the website.")
    response = get(client._url("users/me"), auth=client._auth())
    if response.status_code in (401, 403):
        return finding(CRITICAL, "The website refused Gem AI's login, so student wins aren't saved.",
                       "Make a new application password in WordPress and set it in Railway.")
    if response.status_code >= 400:
        return finding(WARNING, f"The website answered with error {response.status_code}.",
                       "Check again later.")
    return finding(OK, "Student wins can be saved.")


def check_meta(status):
    """status is social_media.meta_status(...). Its error text stays out."""
    if status is None:
        return finding(OFF, "Not set up: posts aren't sent to Facebook or Instagram.")
    if not status["connected"]:
        return finding(CRITICAL, "Facebook refused Gem AI's key.",
                       "Make a new key in Meta Business settings and set it in Railway.")
    if status["missing_permissions"]:
        return finding(WARNING, "Connected, but missing: "
                       + ", ".join(status["missing_permissions"]) + ".",
                       "Add these permissions to the key in Meta Business settings.")
    return finding(OK, f"Connected to {len(status['pages'])} pages.")


def check_database(engine):
    """(finding, PostgreSQL version)"""
    started = time.monotonic()
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            taken = int((time.monotonic() - started) * 1000)
            if engine.dialect.name != "postgresql":
                return finding(OK, f"Answered in {taken} ms."), None
            version = connection.execute(text("SHOW server_version")).scalar().split()[0]
            size = connection.execute(
                text("SELECT pg_database_size(current_database())")).scalar()
    except Exception as error:
        return finding(CRITICAL, f"The database didn't answer ({type(error).__name__}).",
                       "Check the Postgres service in Railway."), None
    detail = f"Answered in {taken} ms. It holds {size / 1024 ** 2:,.0f} MB."
    if taken > 2000:
        return finding(WARNING, detail, "It is slow. Check the Postgres service in Railway."), version
    return finding(OK, detail), version


def check_quiz_runs(failed_centres):
    """failed_centres: centres whose most recent weekly quiz run failed."""
    if failed_centres:
        return finding(WARNING, "The last automatic quiz run failed for: "
                       + ", ".join(sorted(failed_centres)) + ".",
                       "See Scheduler Runs in the centre's Gamified Quiz page.")
    return finding(OK, "No failed runs.")


def ask_claude_one_word(model):
    import anthropic

    anthropic.Anthropic(timeout=20, max_retries=1).messages.create(
        model=model, max_tokens=200, output_config={"effort": "low"},
        messages=[{"role": "user", "content": "Reply with the word OK."}],
    )


def check_quiz_writer(ask=ask_claude_one_word, environ=os.environ):
    """Which AI writes the quizzes, and whether Claude's key works.

    OpenAI steps in whenever Claude fails, so nothing here is more than a
    warning. OpenAI's own key is checked under "OpenAI account".
    """
    backup = quiz_generator.OPENAI_MODELS[0]
    if not environ.get("ANTHROPIC_API_KEY"):
        return finding(OK, f"OpenAI ({backup}) writes the quizzes. Claude is not set up: "
                       "there is no ANTHROPIC_API_KEY in Railway.")
    model = quiz_generator.CLAUDE_MODELS[0]
    try:
        ask(model)
    except Exception as error:
        kind = type(error).__name__
        words = str(error).lower()  # only searched, never shown
        if (getattr(error, "status_code", None) == 402 or "credit balance" in words
                or "usage limit" in words):
            problem = "the Anthropic account is out of credit or at its spending limit"
            action = "Add credit or raise the limit in the Claude Console's billing page."
        elif kind in ("AuthenticationError", "PermissionDeniedError"):
            problem = "Anthropic refused Gem AI's key"
            action = "Check ANTHROPIC_API_KEY in Railway."
        elif kind == "NotFoundError":
            problem = f"Anthropic doesn't offer {model} to this account"
            action = "The model needs to be changed in the code."
        else:
            problem = f"Claude didn't answer a test question ({kind})"
            action = "Check status.claude.com, then check again."
        return finding(WARNING, f"OpenAI ({backup}) writes the quizzes for now, because "
                       f"{problem}.", action)
    return finding(OK, f"Claude ({model}) writes the quizzes, and its key works. "
                   f"OpenAI ({backup}) is the backup.")


def ask_chatbot(token, get=_get):
    """The chatbot backend's own report, or None if it gives none."""
    if not token:
        return None
    # Longer than that backend's own checks can take.
    response = get(f"{CHATBOT_URL}/health-report", timeout=60,
                   headers={"Authorization": f"Bearer {token}"})
    return response.json() if response.status_code == 200 else None


# ---------------------------------------------------------------------------
# One full check
# ---------------------------------------------------------------------------

def model_use(backend, name):
    if "embedding" in name:
        return "Finding the right booklet pages"
    if "tts" in name or "audio" in name:
        return "Reading answers aloud"
    return MODEL_USES[backend]


def collect(sources, openai_dates, today):
    """Every check, as a flat list. `sources` maps a name to a function."""
    found = run_together(sources)
    checks = []
    reports = {"main": found["main"], "chatbot": found["chatbot"]}

    for backend, report in reports.items():
        label = BACKENDS[backend]
        if not isinstance(report, dict) or "models" not in report:
            checks.append(check(
                f"report-{backend}", "ai", label, "Its AI models and services",
                finding(WARNING if backend == "chatbot" else CRITICAL,
                        "It gave no health report, so its AI models weren't checked.",
                        "Check that it is running and up to date in Railway."),
            ))
            continue
        checks.append(check(f"openai-{backend}", "ai", f"OpenAI account ({label.lower()})",
                            MODEL_USES[backend], report["openai"]))
        for model in report["models"]:
            day = dates.switch_off_day(model["name"], openai_dates)
            checks.append(check(
                f"model-{backend}-{model['name']}", "ai", model["name"],
                model_use(backend, model["name"]) + (" (backup)" if model["backup"] else ""),
                check_model(model, day, today), day))
        checks.append(check(f"storage-{backend}", "services", f"Google storage ({label.lower()})",
                            "Exam and notification pictures" if backend == "main" else "Booklets",
                            report["storage"]))
        for key, name, table in (("python", "Python", dates.PYTHON),
                                 ("langchain", "LangChain", dates.LANGCHAIN)):
            version = report["software"].get(key)
            if version:
                result, day = check_software(table, version, today)
                checks.append(check(
                    f"{key}-{backend}", "software", f"{name} ({label.lower()})",
                    "The language it is written in" if key == "python" else "Booklet search tools",
                    result, day))

    for key, name, used_for in (
        ("sendgrid", "SendGrid", "All emails, including login codes"),
        ("wordpress", "WordPress login", "Student wins on the website"),
        ("meta", "Facebook and Instagram", "Social media posts"),
        ("quizzes", "Automatic quiz runs", "Weekly gamified quizzes"),
        ("quiz-writer", "Quiz AI", "Writing and checking gamified quizzes"),
    ):
        checks.append(check(key, "services", name, used_for, found[key]))

    database = found["database"]
    result, version = database if isinstance(database, tuple) else (database, None)
    checks.append(check("database", "services", "Database", "All students, exams and results", result))
    if version:
        result, day = check_software(dates.POSTGRESQL, version, today)
        checks.append(check("postgresql", "software", "PostgreSQL", "The database software", result, day))

    for name, hosts in WEBSITES.items():
        checks.append(check(f"website-{hosts[0]}", "websites", name, ", ".join(hosts), found[name]))
    return checks


ORDER = {CRITICAL: 0, WARNING: 1, OK: 2, OFF: 3}


def alerts_in(checks):
    """What needs attention, most urgent first."""
    return sorted(
        (c for c in checks if c["status"] in (CRITICAL, WARNING)),
        key=lambda c: (ORDER[c["status"]], c["date"] or "0"),
    )


def alert_email(alerts):
    items = "".join(
        f"<li><b>{html.escape(a['name'])}</b> ({html.escape(a['used_for'])}): "
        f"{html.escape(a['detail'])} {html.escape(a['action'] or '')}</li>"
        for a in alerts
    )
    subject = f"Gem AI needs attention: {alerts[0]['name']}"
    if len(alerts) > 1:
        subject += f" and {len(alerts) - 1} more"
    return subject, (
        f"<p>The Gem AI health check found something urgent.</p><ul>{items}</ul>"
        '<p><a href="https://gemai.gemkidsacademy.com.au/admin/health">Open the health dashboard</a></p>'
        "<p>You get one email for each new problem, not a reminder every time. "
        "You can turn these emails off on the dashboard.</p>"
    )


def welcome_email():
    return "Gem AI health emails are on", (
        "<p>This address now gets an email when the Gem AI health check finds something urgent.</p>"
        '<p><a href="https://gemai.gemkidsacademy.com.au/admin/health">Open the health dashboard</a> '
        "to change the address or turn these emails off.</p>"
    )


CONFIRM_AFTER = 10 * 60  # seconds


def urgent_ids(checks):
    return {c["id"] for c in checks if c["status"] == CRITICAL}


class HealthMonitor:
    def __init__(self, session_factory, sources, send_email, fetch_dates=dates.fetch_openai_list,
                 now=utc_now):
        self.session_factory = session_factory
        self.sources = sources
        self.send_email = send_email
        self.fetch_dates = fetch_dates
        self.now = now
        self._busy = threading.Lock()
        self._new_problem = False  # the last check found one the check before it didn't

    def settings(self, db):
        row = db.get(HealthSettings, 1)
        if row is None:
            row = HealthSettings(id=1, email_alerts=False, emailed="[]")
            db.add(row)
            db.flush()
        return row

    def run(self):
        """Checks everything and saves it. False if a check is already running."""
        if not self._busy.acquire(blocking=False):
            return False
        try:
            self._run()
            return True
        finally:
            self._busy.release()

    def run_scheduled(self, wait=time.sleep):
        """Looks again a little later at a new urgent problem, so that a short
        hiccup isn't emailed or left on the dashboard until the next check."""
        self.run()
        if self._new_problem:
            wait(CONFIRM_AFTER)
            self.run()

    def _run(self):
        started = time.monotonic()
        now = self.now()
        fresh = self.fetch_dates()
        db = self.session_factory()
        try:
            settings = self.settings(db)
            if fresh:
                settings.openai_dates = json.dumps(fresh)
                settings.openai_dates_read_at = now
            known = json.loads(settings.openai_dates) if settings.openai_dates else dates.SAVED
            db.commit()

            before = db.query(HealthRun).order_by(HealthRun.ran_at.desc(), HealthRun.id.desc()).first()
            seen_before = urgent_ids(json.loads(before.checks)) if before else set()
            checks = collect(self.sources, known, now.date())
            self._new_problem = bool(urgent_ids(checks) - seen_before)
            db.add(HealthRun(ran_at=now, seconds=round(time.monotonic() - started),
                             checks=json.dumps(checks), dates_read=bool(fresh)))
            db.query(HealthRun).filter(
                HealthRun.ran_at < now - timedelta(days=KEEP_DAYS)).delete()
            db.commit()
            self._email(db, settings, checks, seen_before)
        finally:
            db.close()

    def _email(self, db, settings, checks, seen_before):
        """Only problems that two checks in a row found."""
        urgent = [a for a in alerts_in(checks) if a["status"] == CRITICAL and a["id"] in seen_before]
        already = set(json.loads(settings.emailed))
        new = [a for a in urgent if a["id"] not in already]
        if not settings.email_alerts or not settings.email:
            return
        if new:
            try:
                self.send_email(settings.email, *alert_email(new))
            except Exception as error:
                # Not marked as emailed, so the next check tries again.
                print(f"[HEALTH] alert email failed: {type(error).__name__}")
                return
        settings.emailed = json.dumps([a["id"] for a in urgent])
        db.commit()

    def report(self, db):
        settings = self.settings(db)
        db.commit()
        runs = (
            db.query(HealthRun)
            .filter(HealthRun.ran_at >= self.now() - timedelta(days=HISTORY_DAYS))
            .order_by(HealthRun.ran_at)
            .all()
        )
        latest = runs[-1] if runs else None
        checks = json.loads(latest.checks) if latest else []
        read_at = settings.openai_dates_read_at
        return {
            "ran_at": _utc(latest.ran_at) if latest else None,
            "checks": checks,
            "alerts": [a["id"] for a in alerts_in(checks)],
            "history": [
                {"ran_at": _utc(run.ran_at),
                 "statuses": {c["id"]: c["status"] for c in json.loads(run.checks)}}
                for run in runs
            ],
            "openai_list": {
                "url": dates.OPENAI_LIST_URL,
                "read_now": bool(latest and latest.dates_read),
                "read_at": _utc(read_at) if read_at else f"{dates.SAVED_ON}T00:00:00Z",
            },
            "email_alerts": {"on": settings.email_alerts, "email": settings.email},
        }


def _utc(moment):
    return moment.replace(microsecond=0).isoformat() + "Z"


def create_router(monitor, require_super_admin):
    router = APIRouter(prefix="/health-dashboard")

    @router.get("")
    def read(admin=Depends(require_super_admin)):
        db = monitor.session_factory()
        try:
            report = monitor.report(db)
            # The address to suggest before one is chosen.
            report["email_alerts"]["email"] = report["email_alerts"]["email"] or admin.email
            return report
        finally:
            db.close()

    @router.post("/check")
    def check_now(admin=Depends(require_super_admin)):
        if not monitor.run():
            raise HTTPException(status_code=409, detail="A check is already running. Try again in a minute.")
        return read(admin)

    @router.put("/email-alerts")
    def email_alerts(choice: EmailAlerts, admin=Depends(require_super_admin)):
        email = choice.email or admin.email
        if choice.on and not email:
            raise HTTPException(status_code=400, detail="Enter the email address to use.")
        if choice.on:
            try:
                monitor.send_email(email, *welcome_email())
            except Exception as error:
                print(f"[HEALTH] welcome email failed: {type(error).__name__}")
                raise HTTPException(
                    status_code=502,
                    detail="The test email couldn't be sent, so nothing was changed. "
                           "Check the SendGrid row above.") from None
        db = monitor.session_factory()
        try:
            settings = monitor.settings(db)
            settings.email_alerts = choice.on
            if choice.on:
                settings.email = email
            settings.emailed = "[]"  # the next check emails what is urgent then
            db.commit()
        finally:
            db.close()
        return read(admin)

    return router
