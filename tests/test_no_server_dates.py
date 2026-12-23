"""Stops server-time dates from coming back into main.py.

The server runs in UTC, so each pattern below gives a date that is a day
behind Sydney until late morning. Use the helpers in academy_time.py, or
center_now / center_today in main.py, instead."""
import re
from pathlib import Path

import pytest

SOURCE = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")

FORBIDDEN = {
    r"\bdate\.today\(\)": "center_today(db, center_code)",
    r"\bfunc\.date\(": "sql_local_date(column, center_tz)",
    r"\bfunc\.current_date\(": "center_today(db, center_code)",
    r"\b(created|completed|started|submitted|generated)_at\.date\(\)": "local_date(value, center_tz)",
    r"ZoneInfo\(\s*[\"']": "center_zone(db, center_code)",
    r"\bfunc\.timezone\(|AT TIME ZONE": "sql_local_date(column, center_tz)",
    r"configuration\.timezone\s*\)": "center_zone(db, center_code)",
}


@pytest.mark.parametrize("pattern,instead", FORBIDDEN.items())
def test_main_does_not_use_server_dates(pattern, instead):
    lines = [
        f"main.py:{SOURCE.count(chr(10), 0, match.start()) + 1}"
        for match in re.finditer(pattern, SOURCE)
    ]
    assert not lines, f"Use {instead} instead at {lines}"
