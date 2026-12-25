"""Reading the Academy Bookings export. All people here are made up."""
import io
import os
import sys
from datetime import date, time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from academy_bookings import ExportError, read_class_name, read_export

HEADER = ("Date", "Class", "Status", "Brand", "Student Name", "Parent Name", "Parent Email",
          "Parent Mobile", "Student DOB", "Student Grade", "Student Medical")


def booking(cls, student, status="Paid", grade="Year 5", email="p@example.com",
            booked="02/09/2026", brand="Gem Kids Academy"):
    return (booked, cls, status, brand, student, "P", email, "0400 000 000", "01/02/2016", grade, "None")


def excel(*rows, header=HEADER):
    from openpyxl import Workbook

    book = Workbook()
    for row in (header, *rows):
        book.active.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


@pytest.mark.parametrize("name, program, years, days, start, end", [
    ("Kindergarten-Monday: Maths & English 6:00-8:00 PM", "foundational", ["Kindergarten"], ["Monday"], time(18), time(20)),
    ("Year 6- Tuesday-Foundational Maths & English 3:30 pm-06:00 pm", "foundational", ["Year 6"], ["Tuesday"], time(15, 30), time(18)),
    ("Year 1,2 - Foundational - Maths - Monday & Friday - 3:15pm to 5.45pm", "foundational", ["Year 1", "Year 2"], ["Monday", "Friday"], time(15, 15), time(17, 45)),
    ("Year 5 Selective Tuesday 5:00 PM-8:00 PM", "selective", ["Year 5"], ["Tuesday"], time(17), time(20)),
    ("OC - Friday - 3:30pm to 6.00pm", "oc", [], ["Friday"], time(15, 30), time(18)),
    ("NAPLAN - Year 3 - Sunday 11-1 pm", "naplan", ["Year 3"], ["Sunday"], time(11), time(13)),
    # The name says no program, so the admin is asked.
    ("Year 6-Friday 3:30 pm-6:00 pm", "", ["Year 6"], ["Friday"], time(15, 30), time(18)),
])
def test_a_class_name_is_read(name, program, years, days, start, end):
    assert read_class_name(name) == {
        "program": program, "years": years, "days": days,
        "start_time": start, "end_time": end, "skip_reason": "",
    }


@pytest.mark.parametrize("name, reason", [
    ("Homework - Saturday - 2:00 PM to 4:00 PM", "Homework support"),
    ("Year 6 Selective Crash Course", "Short course"),
    ("Selective Test - Boot Camp - 14/04/2025 to 16/04/2025", "Short course"),
    ("Free Mock Test - OC", "Free test or assessment"),
    ("Year 4 ( 1 to 1) - Foundational - Wednesday - 7:00pm to 8:00pm", "One-to-one"),
    ("Year 1 one-to-one Foundation Class 6:00-7:00 pm", "One-to-one"),
    ("Game Design-Friday- 6:00-7:15 PM", "Robotics or coding"),
    ("Year 12 Maths Advance: 6:30 pm-8:30 pm", "No Gem AI program in the name"),
    ("TEST", "Test entry"),
])
def test_a_class_that_is_not_a_weekly_class_says_why(name, reason):
    assert read_class_name(name)["skip_reason"] == reason


def test_the_brand_tells_a_robotics_class():
    assert read_class_name("Monday club", "RoboThink Australia")["skip_reason"] == "Robotics or coding"


def test_everyone_not_cancelled_is_attending_once():
    classes = read_export(excel(
        booking("A", "Amy  Lee", booked="03/02/2025"),
        booking("A", "amy lee", email="P@example.com "),
        booking("A", "Ben", status="Pending Payment", grade=5),
        booking("A", "Cam", status="Cancelled"),
        booking("B", "Cam", status=" cancelled"),
    ))
    assert list(classes) == ["A"]
    assert list(classes["A"]["students"].values()) == [
        {"name": "Amy Lee", "parent_email": "p@example.com", "grade": "Year 5", "booked_on": date(2025, 2, 3)},
        {"name": "Ben", "parent_email": "p@example.com", "grade": "Year 5", "booked_on": date(2026, 9, 2)},
    ]


def test_a_csv_is_read_too():
    text = "\n".join(",".join(str(c) for c in row) for row in (HEADER, booking("A", "Zoë")))
    for encoding in ("utf-8-sig", "cp1252"):
        assert [s["name"] for s in read_export(text.encode(encoding))["A"]["students"].values()] == ["Zoë"]


@pytest.mark.parametrize("contents, message", [
    (excel(("x",), header=("Name",)), "no column called Date, Class"),
    (excel(booking("A", "Amy", status="Cancelled")), "no current enrolments"),
    (b"PK broken", "can't be opened"),
    (b"", "no column called"),
])
def test_a_wrong_file_is_refused(contents, message):
    with pytest.raises(ExportError, match=message):
        read_export(contents)
