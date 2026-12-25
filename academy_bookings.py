"""Reads the enrolments export (Excel or CSV) from Academy Bookings.

A class there is only a name typed by hand, such as "Year 5 Selective Tuesday
5:00 PM-8:00 PM", so the program, years, days and times are worked out from
it. The centre admin checks the result once per class.

The export also holds phone numbers, birth dates and medical notes. Only the
columns in COLUMNS are ever looked at.
"""
import csv
import io
import re
from collections import Counter
from datetime import date, datetime, time
from typing import Dict, List, Optional

COLUMNS = ("Date", "Class", "Status", "Brand", "Student Name", "Parent Email", "Student Grade")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
YEARS = ("Kindergarten",) + tuple(f"Year {n}" for n in range(1, 13))

# Why a class is not a weekly teaching class, by words in its name.
NOT_WEEKLY = (
    (r"\bhomework\b", "Homework support"),
    (r"\bcamp\b|\bholiday\b|\bcrash\b|\bworkshop\b", "Short course"),
    (r"\bmock\b|\bfree\b|\bassessment\b", "Free test or assessment"),
    (r"\brobot|\bcoding\b|\bminecraft\b|\broblox\b|\bgame design\b|\bafter school\b", "Robotics or coding"),
    (r"\bone[ -]to[ -]one\b|\b1 ?(?:to|:) ?1\b", "One-to-one"),
    (r"^test$", "Test entry"),
)


class ExportError(ValueError):
    """The file can't be used. The message is for the person who uploaded it."""


def tidy(value) -> str:
    return " ".join(str(value if value is not None else "").split())


def person_key(name) -> str:
    return tidy(name).lower()


def _rows(contents: bytes) -> List[tuple]:
    if contents[:2] == b"PK":  # an Excel file is a zip
        from openpyxl import load_workbook

        try:
            book = load_workbook(io.BytesIO(contents), read_only=True, data_only=True)
            return list(book.worksheets[0].iter_rows(values_only=True))
        except Exception:
            raise ExportError("This Excel file can't be opened. Please export it again.")
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = contents.decode("cp1252", errors="replace")
    return [tuple(row) for row in csv.reader(io.StringIO(text))]


def _booked_on(value) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    try:
        return datetime.strptime(tidy(value), "%d/%m/%Y").date()
    except ValueError:
        return None


def grade_name(value) -> str:
    """"Year 5" for "Year 5", "5" and 5."""
    text = tidy(value)
    return f"Year {int(text)}" if text.isdecimal() else text


def read_export(contents: bytes) -> Dict[str, dict]:
    """The classes that students are attending, by class name.

    An enrolment renews every term until it is cancelled, so anything not
    cancelled counts, however old its booking date is. A student booked twice
    into a class is listed once.
    """
    rows = _rows(contents)
    header = [tidy(cell) for cell in rows[0]] if rows else []
    missing = [column for column in COLUMNS if column not in header]
    if missing:
        raise ExportError(
            "This doesn't look like the enrolments export from Academy Bookings. "
            f"It has no column called {', '.join(missing)}."
        )
    place = [header.index(column) for column in COLUMNS]
    classes: Dict[str, dict] = {}
    for row in rows[1:]:
        booked, name, status, brand, student, email, grade = (
            row[n] if n < len(row) else None for n in place
        )
        name, student = tidy(name), tidy(student)
        if not name or not student or tidy(status).lower() in ("cancelled", "canceled"):
            continue
        found = classes.setdefault(name, {"brand": tidy(brand), "students": {}})
        email = tidy(email).lower()
        found["students"].setdefault((person_key(student), email), {
            "name": student,
            "parent_email": email,
            "grade": grade_name(grade),
            "booked_on": _booked_on(booked),
        })
    if not classes:
        raise ExportError("There are no current enrolments in this file.")
    return classes


def _clock(hour, minute, half) -> Optional[time]:
    hour, minute = int(hour), int(minute or 0)
    if not 1 <= hour <= 12 or minute > 59:
        return None
    return time(hour % 12 + (12 if half == "pm" else 0), minute)


def _times(text):
    found = re.search(
        r"(\d{1,2})(?:[:.](\d\d))?\s*(am|pm)?\s*(?:to|-|\u2013)\s*(\d{1,2})(?:[:.](\d\d))?\s*(am|pm)\b", text)
    if not found:
        return None, None
    hour, minute, half, end_hour, end_minute, end_half = found.groups()
    end = _clock(end_hour, end_minute, end_half)
    start = _clock(hour, minute, half or end_half)
    if start and end and start >= end and not half:
        start = _clock(hour, minute, "am")  # 11-1 pm
    return (start, end) if start and end and start < end else (None, None)


def read_class_name(name: str, brand: str = "") -> dict:
    """What a class name says. Anything it doesn't say is left empty.

    skip_reason is set if it is not a weekly teaching class.
    """
    text = tidy(name).lower()
    skip = next((why for words, why in NOT_WEEKLY if re.search(words, text)), "")
    if not skip and "robothink" in brand.lower():
        skip = "Robotics or coding"

    years = []
    if re.search(r"\bkinder", text):
        years.append("Kindergarten")
    for group in re.findall(r"\byears? ?(\d{1,2}(?: ?(?:,|&|and) ?\d{1,2}\b)*)", text):
        for number in re.findall(r"\d+", group):
            if f"Year {number}" in YEARS and f"Year {number}" not in years:
                years.append(f"Year {number}")

    program = ""
    if re.search(r"\bselective\b", text):
        program = "selective"
    elif re.search(r"\boc\b|\bopportunity class\b", text):
        program = "oc"
    elif re.search(r"\bnaplan\b", text):
        program = "naplan"
    elif re.search(r"\bfoundation", text):
        program = "foundational"
    elif re.search(r"maths? (?:&|and) english|english (?:&|and) maths?", text) and years \
            and max(YEARS.index(year) for year in years) <= 8:
        program = "foundational"

    if not skip and not program and (not years or max(YEARS.index(year) for year in years) > 8):
        skip = "No Gem AI program in the name"

    start, end = _times(text)
    return {
        "program": program,
        "years": years,
        "days": [day for day in DAYS if re.search(rf"\b{day.lower()}s?\b", text)],
        "start_time": start,
        "end_time": end,
        "skip_reason": skip,
    }


def usual_grades(students: Dict[tuple, dict]) -> List[str]:
    """The students' grades, most common first."""
    return [grade for grade, _ in Counter(s["grade"] for s in students.values()).most_common() if grade]
