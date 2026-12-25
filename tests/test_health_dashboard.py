"""The health dashboard: what counts as a problem, who may see it, and emails."""
import json
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import health_dashboard as hd  # noqa: E402
import switch_off_dates as dates  # noqa: E402
from service_health import CRITICAL, OFF, OK, WARNING, finding  # noqa: E402

TODAY = date(2026, 12, 24)
FINE = finding(OK, "Fine.")


# --- switch-off dates -------------------------------------------------------

def page(extra=""):
    rows = "".join(
        f"<tr><td>Jan {day}, 2027</td><td><code>gpt-old-{day}</code></td>"
        "<td>Upcoming</td><td><code>gpt-new</code></td></tr>" for day in range(1, 26))
    return ("<table><tr><th>Shutdown date</th><th>Model</th><th>Status</th></tr>"
            f"{rows}{extra}</table>")


def test_reads_openai_page():
    found = dates.read_openai_list(page(
        "<tr><td>2026-10-23</td><td><code>gpt-4o-mini-tts</code><br><code>gpt-4.1</code>, "
        "<code>o1</code></td><td><code>gpt-6-luna</code></td></tr>"))
    assert found["gpt-old-14"] == "2027-01-14"
    assert found["gpt-4o-mini-tts"] == found["gpt-4.1"] == found["o1"] == "2026-10-23"
    assert "gpt-new" not in found and "gpt-6-luna" not in found


@pytest.mark.parametrize("text", ["", "<p>Moved</p>", "<table><tr><td>Jan 1, 2027</td>"
                                  "<td>gpt-a</td><td>gpt-b</td></tr></table>"])
def test_a_changed_page_is_not_mistaken_for_no_switch_offs(text):
    assert dates.read_openai_list(text) is None


def test_dated_copies_follow_their_model():
    known = {"gpt-4.1-mini": "2027-01-14"}
    assert dates.switch_off_day("gpt-4.1-mini-2025-04-14", known) == "2027-01-14"
    assert dates.switch_off_day("gpt-6-luna", known) is None


@pytest.mark.parametrize("backup,offered,switch_off,status", [
    (False, True, None, OK),
    (False, True, "2027-12-01", OK),
    (False, True, "2027-03-01", WARNING),
    (False, True, "2027-01-14", CRITICAL),
    (False, True, "2026-12-23", CRITICAL),
    (False, False, None, CRITICAL),
    (False, None, None, WARNING),
    (True, True, None, OK),
    (True, True, "2027-01-14", WARNING),
    (True, False, "2026-12-23", WARNING),
])
def test_model_status(backup, offered, switch_off, status):
    model = {"name": "gpt-a", "backup": backup, "offered": offered}
    assert hd.check_model(model, switch_off, TODAY)["status"] == status


@pytest.mark.parametrize("version,status", [
    ("3.10.12", WARNING), ("3.11.9", OK), ("9.9", OK), (None, OFF)])
def test_software_status(version, status):
    assert hd.check_software(dates.PYTHON, version, TODAY)[0]["status"] == status


# --- services ---------------------------------------------------------------

def reply(status=200, body=None, text=""):
    return SimpleNamespace(status_code=status, json=lambda: body or {}, text=text)


@pytest.mark.parametrize("code,left,status", [
    (200, 60, OK), (200, 10, WARNING), (200, 2, CRITICAL), (503, 60, CRITICAL)])
def test_website_status(code, left, status):
    result = hd.check_website(["a.test"], lambda url: reply(code), lambda host: left, pause=0)
    assert result["status"] == status


def test_website_gets_a_second_try():
    answers = [ConnectionError(), reply()]

    def get(url):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert hd.check_website(["a.test"], get, lambda host: 60, pause=0)["status"] == OK
    answers[:] = [ConnectionError(), ConnectionError()]
    assert hd.check_website(["a.test"], get, lambda host: 60, pause=0)["status"] == CRITICAL


@pytest.mark.parametrize("kind,why", [
    ("ReadTimeout", "took too long to answer"), ("ConnectionError", "didn't accept the connection")])
@pytest.mark.parametrize("elsewhere,status", [
    (None, CRITICAL), (lambda: False, CRITICAL), (lambda: 1 / 0, CRITICAL), (lambda: True, WARNING)])
def test_a_site_that_does_not_answer_says_why(kind, why, elsewhere, status):
    def get(url):
        raise type(kind, (Exception,), {})("http://secret")

    result = hd.check_website(["a.test"], get, lambda host: 60, pause=0, answers_elsewhere=elsewhere)
    assert result["status"] == status and why in result["detail"]
    assert "secret" not in str(result)


WORDFENCE = "<p>Your access to this site has been limited by the site owner</p>"


@pytest.mark.parametrize("answer,elsewhere,status,words", [
    (reply(503, text=WORDFENCE), None, WARNING, "Wordfence"),
    (reply(503), lambda: True, WARNING, "is up"),
    (reply(503), lambda: False, CRITICAL, "error 503"),
    (reply(503), None, CRITICAL, "error 503"),
    (reply(500, text="wordfence.css"), lambda: False, CRITICAL, "error 500"),
])
def test_a_site_that_only_turns_this_server_away_is_not_down(answer, elsewhere, status, words):
    result = hd.check_website(["a.test"], lambda url: answer, lambda host: 60, pause=0,
                              answers_elsewhere=elsewhere)
    assert result["status"] == status and words in result["detail"]


def test_a_passing_server_error_is_not_reported():
    answers = [reply(502), reply()]
    result = hd.check_website(["a.test"], lambda url: answers.pop(0), lambda host: 60, pause=0)
    assert result["status"] == OK


@pytest.mark.parametrize("scopes,credits,status", [
    (reply(401), None, CRITICAL),
    (reply(200, {"scopes": []}), None, CRITICAL),
    (reply(200, {"scopes": ["mail.send"]}), reply(403), OK),
    (reply(200, {"scopes": ["mail.send"]}), reply(200, {"remain": 900, "total": 1000}), OK),
    (reply(200, {"scopes": ["mail.send"]}), reply(200, {"remain": 50, "total": 1000}), WARNING),
    (reply(200, {"scopes": ["mail.send"]}), reply(200, {"remain": 0, "total": 1000}), CRITICAL),
])
def test_sendgrid_status(scopes, credits, status):
    result = hd.check_sendgrid(
        "SG.secret", lambda url, headers: scopes if url.endswith("scopes") else credits)
    assert result["status"] == status
    assert "SG.secret" not in json.dumps(result)


def test_meta_error_text_stays_out():
    status = {"connected": False, "problem": "Meta refused the key: EAAsecret"}
    result = hd.check_meta(status)
    assert result["status"] == CRITICAL and "EAAsecret" not in json.dumps(result)


# --- the whole thing --------------------------------------------------------

def report(model="gpt-4o-mini", openai=FINE):
    return {"models": [{"name": model, "backup": False, "offered": True}],
            "openai": openai, "storage": FINE,
            "software": {"python": "3.11.9", "langchain": None}}


@pytest.fixture
def world():
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    hd.HealthBase.metadata.create_all(engine)
    state = SimpleNamespace(
        now=datetime(2026, 12, 24, 12, 0), page=None, emails=[], fail_email=False,
        found={"main": report(), "chatbot": report("gpt-6-luna"),
               "database": lambda: hd.check_database(engine)})

    def source(key):
        def run():
            value = state.found.get(key, FINE)
            return value() if callable(value) else value
        return run

    def send(*email):
        if state.fail_email:
            raise RuntimeError
        state.emails.append(email)

    keys = ["main", "chatbot", "database", "sendgrid", "wordpress", "meta", "quizzes",
            "quiz-writer", *hd.WEBSITES]
    state.monitor = hd.HealthMonitor(
        sessionmaker(bind=engine), {key: source(key) for key in keys}, send,
        fetch_dates=lambda: state.page, now=lambda: state.now)

    def require_super_admin(request: Request):
        if request.headers.get("x-role") != "SUPER_ADMIN":
            raise HTTPException(status_code=403)
        return SimpleNamespace(email=request.headers.get("x-email"))

    app = FastAPI()
    app.include_router(hd.create_router(state.monitor, require_super_admin))
    state.anyone = TestClient(app)
    state.boss = TestClient(app, headers={"x-role": "SUPER_ADMIN", "x-email": "boss@example.com"})
    return state


# --- which AI writes the quizzes ---------------------------------------------

KEY = {"ANTHROPIC_API_KEY": "sk-ant-secret"}


def failing(kind, words="", **extra):
    def ask(model):
        raise type(kind, (Exception,), extra)(f"{words} sk-ant-secret")
    return ask


def test_quiz_writer_without_a_claude_key_asks_nothing():
    found = hd.check_quiz_writer(ask=failing("ShouldNotBeCalled"), environ={})
    assert found["status"] == OK and found["detail"].startswith("OpenAI (gpt-")
    assert "no ANTHROPIC_API_KEY" in found["detail"]


def test_quiz_writer_with_a_working_claude_key():
    asked = []
    found = hd.check_quiz_writer(ask=asked.append, environ=KEY)
    assert found["status"] == OK and "its key works" in found["detail"]
    assert len(asked) == 1 and asked[0].startswith("claude-")


@pytest.mark.parametrize("ask,words", [
    (failing("AuthenticationError"), "refused Gem AI's key"),
    (failing("BadRequestError", "Your credit balance is too low"), "out of credit"),
    (failing("APIStatusError", status_code=402), "out of credit"),
    (failing("NotFoundError"), "doesn't offer"),
    (failing("APITimeoutError"), "didn't answer"),
])
def test_quiz_writer_warns_and_never_shows_the_key(ask, words):
    found = hd.check_quiz_writer(ask=ask, environ=KEY)
    assert found["status"] == WARNING and words in found["detail"]
    assert "OpenAI" in found["detail"] and found["action"]
    assert "secret" not in str(found)


def test_quiz_writer_is_on_the_dashboard(world):
    world.found["quiz-writer"] = lambda: hd.check_quiz_writer(ask=lambda model: None, environ=KEY)
    shown = by_id(world.boss.post("/health-dashboard/check").json())["quiz-writer"]
    assert shown["name"] == "Quiz AI" and shown["group"] == "services"
    assert "Claude" in shown["detail"]


def by_id(body):
    return {c["id"]: c for c in body["checks"]}


def test_only_super_admins(world):
    for method, url in (("GET", ""), ("POST", "/check"), ("PUT", "/email-alerts")):
        answer = world.anyone.request(method, "/health-dashboard" + url, json={"on": True})
        assert answer.status_code == 403


def test_empty_before_the_first_check(world):
    body = world.boss.get("/health-dashboard").json()
    assert body["ran_at"] is None and body["checks"] == [] and body["history"] == []


def test_check_now_reports_the_model_that_is_going(world):
    body = world.boss.post("/health-dashboard/check").json()
    model = by_id(body)["model-main-gpt-4o-mini"]
    assert (model["status"], model["date"]) == (CRITICAL, "2027-01-14")
    assert "21 days" in model["detail"]
    assert body["alerts"] == ["model-main-gpt-4o-mini"]
    assert body["ran_at"] == "2026-12-24T12:00:00Z"
    assert body["openai_list"]["read_now"] is False
    assert len(body["history"]) == 1


def test_uses_the_list_read_from_openai_even_if_the_next_read_fails(world):
    world.page = {"gpt-6-luna": "2027-01-01"}
    world.boss.post("/health-dashboard/check")
    world.page = None
    body = world.boss.post("/health-dashboard/check").json()
    assert body["alerts"] == ["model-chatbot-gpt-6-luna"]
    assert body["openai_list"]["read_at"] == "2026-12-24T12:00:00Z"


@pytest.mark.parametrize("answer", [None, lambda: 1 / 0])
def test_a_silent_chatbot_backend_is_an_alert(world, answer):
    world.found["chatbot"] = answer or (lambda: None)
    body = world.boss.post("/health-dashboard/check").json()
    assert by_id(body)["report-chatbot"]["status"] == WARNING


def test_history_and_clean_up(world):
    world.boss.post("/health-dashboard/check")
    world.now = datetime(2027, 1, 20)
    assert len(world.boss.post("/health-dashboard/check").json()["history"]) == 1
    db = world.monitor.session_factory()
    assert db.query(hd.HealthRun).count() == 2
    world.now = datetime(2027, 4, 1)
    world.monitor.run()
    assert db.query(hd.HealthRun).count() == 2  # the December one is gone


def test_one_check_at_a_time(world):
    with world.monitor._busy:
        assert world.boss.post("/health-dashboard/check").status_code == 409


def test_emails_only_when_on_and_only_for_new_problems(world):
    world.monitor.run()
    assert world.emails == []

    body = world.boss.put("/health-dashboard/email-alerts", json={"on": True}).json()
    assert body["email_alerts"] == {"on": True, "email": "boss@example.com"}
    assert world.emails.pop()[:2] == ("boss@example.com", "Gem AI health emails are on")
    world.monitor.run()
    world.monitor.run()
    assert len(world.emails) == 1
    to, subject, text = world.emails[0]
    assert to == "boss@example.com" and "gpt-4o-mini" in subject and "21 days" in text

    world.found["sendgrid"] = finding(CRITICAL, "Refused.")
    world.monitor.run()
    assert len(world.emails) == 1  # not until a second check finds it too
    world.fail_email = True
    world.monitor.run()
    world.fail_email = False
    world.monitor.run()
    assert len(world.emails) == 2 and "SendGrid" in world.emails[1][1]

    # Fixed, then broken again: that is a new problem.
    world.found["sendgrid"] = FINE
    world.monitor.run()
    world.found["sendgrid"] = finding(CRITICAL, "Refused.")
    world.monitor.run()
    world.monitor.run()
    assert len(world.emails) == 3

    world.boss.put("/health-dashboard/email-alerts", json={"on": False})
    world.monitor.run()
    assert len(world.emails) == 3


def test_a_short_hiccup_is_not_emailed(world):
    world.found["main"] = report("gpt-6-luna")  # nothing else is urgent
    down = finding(CRITICAL, "a.test took too long to answer.")
    waits = []

    def recovers(seconds):
        waits.append(seconds)
        world.found["Main website"] = FINE

    def stays_down(seconds):
        waits.append(seconds)

    world.boss.put("/health-dashboard/email-alerts", json={"on": True})
    world.emails.clear()
    world.monitor.run_scheduled(wait=recovers)
    assert waits == []

    world.found["Main website"] = down
    world.monitor.run_scheduled(wait=recovers)
    assert waits == [hd.CONFIRM_AFTER] and world.emails == []
    assert by_id(world.boss.get("/health-dashboard").json())["website-gemkidsacademy.com.au"]["status"] == OK

    world.found["Main website"] = down
    world.monitor.run_scheduled(wait=stays_down)
    assert len(waits) == 2 and len(world.emails) == 1 and "Main website" in world.emails[0][1]
    world.monitor.run_scheduled(wait=stays_down)  # known already
    assert len(waits) == 2 and len(world.emails) == 1


def test_an_admin_without_an_address_enters_one(world):
    role = {"x-role": "SUPER_ADMIN"}
    url = "/health-dashboard/email-alerts"
    assert world.anyone.put(url, json={"on": True}, headers=role).status_code == 400
    wrong = world.anyone.put(url, json={"on": True, "email": "not an address"}, headers=role)
    assert wrong.status_code == 422

    body = world.anyone.put(url, json={"on": True, "email": "me@example.com"}, headers=role).json()
    assert body["email_alerts"] == {"on": True, "email": "me@example.com"}
    # Turned off, the address is remembered for next time.
    body = world.anyone.put(url, json={"on": False}, headers=role).json()
    assert body["email_alerts"] == {"on": False, "email": "me@example.com"}


def test_stays_off_when_the_test_email_fails(world):
    world.fail_email = True
    answer = world.boss.put("/health-dashboard/email-alerts", json={"on": True})
    assert answer.status_code == 502 and "nothing was changed" in answer.json()["detail"]
    body = world.boss.get("/health-dashboard").json()
    assert body["email_alerts"] == {"on": False, "email": "boss@example.com"}


def test_the_deleted_old_sites_are_not_checked_or_trusted():
    """The old quiz, homework and leaderboard sites were deleted in Dec 2026."""
    from pathlib import Path

    main_py = (Path(__file__).parent.parent / "main.py").read_text(encoding="utf-8")
    block = main_py.split("allow_origins=[", 1)[1].split("]", 1)[0]
    checked = " ".join(host for hosts in hd.WEBSITES.values() for host in hosts)
    for old in ("gamifiedquiz.", "homework.", "leaderboard."):
        assert old + "gemkidsacademy" not in block
        assert old not in checked
    for kept in ("gemai", "exam", "chatbot"):
        for ending in ("com.au", "com"):
            assert f'"https://{kept}.gemkidsacademy.{ending}"' in block
