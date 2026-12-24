"""When the things Gem AI is built on are switched off or stop being supported.

OpenAI's list is read from its website on every health check, so new dates
show up by themselves. SAVED is what that page said on SAVED_ON, for when it
can't be read.
"""
import re
from datetime import date, datetime
from html.parser import HTMLParser

OPENAI_LIST_URL = "https://developers.openai.com/api/docs/deprecations"

SAVED_ON = "2026-12-24"
SAVED = {
    name: day
    for day, names in {
        "2026-10-23": "gpt-3.5-turbo gpt-4 gpt-4-turbo gpt-4.1-nano o1 o3-mini o4-mini gpt-image-1",
        "2026-12-11": "gpt-5 gpt-5-mini gpt-5-nano gpt-5-pro o3 o3-pro",
        "2027-01-06": "tts-1 tts-1-hd gpt-4o-mini-tts",
        "2027-01-14": "gpt-4o gpt-4o-mini gpt-4.1 gpt-4.1-mini",
        "2027-01-20": "gpt-realtime gpt-audio gpt-audio-mini gpt-4o-audio gpt-4o-mini-audio "
                      "gpt-realtime-mini gpt-4o-realtime gpt-4o-mini-realtime",
        "2027-02-10": "gpt-image-2",
        "2027-02-26": "whisper-1 gpt-4o-transcribe gpt-4o-mini-transcribe",
        "2027-04-01": "gpt-5.1 gpt-5.3-codex gpt-5.4-nano",
        "2027-06-01": "gpt-realtime-2 gpt-live-1",
    }.items()
    for name in names.split()
}

# Published end of support. Things keep running after these dates, but get no
# more security fixes.
# https://devguide.python.org/versions/ (the month; its last day is used here)
PYTHON = {"3.10": "2026-10-31", "3.11": "2027-10-31", "3.12": "2028-10-31",
          "3.13": "2029-10-31", "3.14": "2030-10-31"}
# https://www.postgresql.org/support/versioning/
POSTGRESQL = {"13": "2025-11-13", "14": "2026-11-12", "15": "2027-11-11",
              "16": "2028-11-09", "17": "2029-11-08", "18": "2030-11-14"}
# https://docs.langchain.com/oss/python/release-policy (1.x has no end date yet)
LANGCHAIN = {"0.3": "2026-12-31"}


class _Rows(HTMLParser):
    """The text of every table row on a page, cell by cell."""

    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join(self._cell))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def _day(text):
    text = " ".join(text.split()).replace("\u2011", "-")
    for pattern, shapes in (
        (r"\d{4}-\d{2}-\d{2}", ("%Y-%m-%d",)),
        (r"[A-Z][a-z]+\.? \d{1,2}, \d{4}", ("%b %d, %Y", "%B %d, %Y")),
    ):
        match = re.search(pattern, text)
        for shape in shapes if match else ():
            try:
                return datetime.strptime(match.group().replace(".", ""), shape).date().isoformat()
            except ValueError:
                continue
    return None


def read_openai_list(page):
    """{model: day it is switched off} from OpenAI's page, or None when the
    page doesn't look the way this expects."""
    parser = _Rows()
    parser.feed(page)
    found = {}
    for row in parser.rows:
        day = _day(row[0]) if len(row) > 2 else None
        if not day:
            continue
        # Only the second cell: later ones name the replacements.
        for name in re.findall(r"[a-z][a-z0-9]*(?:[-.][a-z0-9.]+)+|\bo\d\b", row[1]):
            # A model listed twice counts from its first date.
            found[name] = min(day, found.get(name, day))
    return found if len(found) >= 20 else None


def fetch_openai_list():
    import requests

    try:
        response = requests.get(OPENAI_LIST_URL, timeout=20)
        response.raise_for_status()
        return read_openai_list(response.text)
    except requests.RequestException:
        return None


def switch_off_day(model, dates):
    """A dated copy such as gpt-4.1-mini-2025-04-14 goes with its main name."""
    return dates.get(model) or dates.get(re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model))


def days_until(day, today):
    return (date.fromisoformat(day) - today).days
