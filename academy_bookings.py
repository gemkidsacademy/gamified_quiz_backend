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
PROGRAMS = ("Foundational", "NAPLAN", "OC", "Selective")
# A class that is taught but has no quizzes or booklets, such as Year 11 maths.
NO_PROGRAM = "none"

# Why a class is not a weekly teaching class, by words in its name.
NOT_WEEKLY = (
    (r"\bhomework\b", "Homework support"),
    (r"\bcamp\b|\bholiday\b|\bcrash\b|\bworkshop\b", "Short course"),
    (r"\bmock\b|\bfree\b|\bassessment\b", "Free test or assessment"),
    (r"\brobot|\bcoding\b|\bminecraft\b|\broblox\b|\bgame design\b|\bafter school\b", "Robotics or coding"),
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


def year_number(name) -> Optional[int]:
    """5 for "Year 5" and "Grade 5", and 0 for the first year of school."""
    text = tidy(name).lower()
    number = re.search(r"\d+", text)
    if number:
        return int(number.group())
    return 0 if re.search(r"\bkind|\bprep\b", text) else None


def year_names(centre_years) -> List[str]:
    """The years to choose from, called what the centre calls them.

    Students find their booklets in Google Drive by these names, so a centre
    with "Grade 5" must not be given "Year 5".
    """
    own = {year_number(name): name for name in sorted(centre_years, reverse=True)}
    return [own.get(number, name) for number, name in enumerate(YEARS)]


def _program(text, programs) -> str:
    """The centre's program that a class name means, or empty."""
    named = {name.strip().lower(): name for name in programs}
    for words, program in (
        (r"\bselective\b", "selective"),
        (r"\boc\b|\bopportunity class\b", "oc"),
        (r"\bnaplan\b", "naplan"),
        (r"\bfoundation", "foundational"),
    ):
        if re.search(words, text):
            return named.get(program, "")
    # Programs that only some centres have, longest name first.
    return next((named[name] for name in sorted(named, key=len, reverse=True)
                 if name and re.search(rf"\b{re.escape(name)}\b", text)), "")


def read_class_name(name: str, brand: str = "", programs=PROGRAMS, years=YEARS) -> dict:
    """What a class name says, in the centre's own program and year names.
    Anything it doesn't say is left empty.

    skip_reason is set if it is not a weekly teaching class.
    """
    text = tidy(name).lower()
    skip = next((why for words, why in NOT_WEEKLY if re.search(words, text)), "")
    if not skip and "robothink" in brand.lower():
        skip = "Robotics or coding"

    numbers = {0} if re.search(r"\bkind(?:er|y)", text) else set()
    for group in re.findall(r"\b(?:years?|yrs?|grades?) ?(\d{1,2}(?: ?(?:,|&|and) ?\d{1,2}\b)*)", text):
        numbers.update(int(number) for number in re.findall(r"\d+", group))
    if not numbers and re.search(r"\bprep\b", text):
        numbers = {0}
    numbers = {number for number in numbers if number < len(years)}

    program = _program(text, programs)
    if not program and numbers:
        if re.search(r"\b(?:1|one)[ -]?(?:to|on|:|-)[ -]?(?:1|one)\b", text):
            # Gem, 25 Dec 2026: one-to-ones use their year's booklets and quizzes.
            program = _program("foundational", programs)
        elif max(numbers) > 8:
            program = NO_PROGRAM
        elif re.search(r"maths? (?:&|and) english|english (?:&|and) maths?", text):
            program = _program("foundational", programs)
    if not skip and not program and not numbers:
        skip = "No year or program in the name"

    start, end = _times(text)
    return {
        "program": program,
        "years": [years[number] for number in sorted(numbers)],
        "days": [day for day in DAYS if re.search(rf"\b{day.lower()}s?\b", text)],
        "start_time": start,
        "end_time": end,
        "skip_reason": skip,
    }


def usual_grades(students: Dict[tuple, dict]) -> List[str]:
    """The students' grades, most common first."""
    return [grade for grade, _ in Counter(s["grade"] for s in students.values()).most_common() if grade]
