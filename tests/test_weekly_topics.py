"""The weekly topics file: written, filled in and read again."""
import io
import sys
from datetime import date
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from session_topics import TopicsFileError  # noqa: E402
from weekly_topics import SPARE, lines_of, make_file, read_file, topics_to_copy  # noqa: E402

MON, TUE = ("OC", "Year 5", "Monday"), ("OC", "Year 5", "Tuesday")
KINDER = ("Foundational", "Kindergarten", "Friday")
PROGRAMS, YEARS = ["OC", "Foundational", "Selective"], ["Kindergarten", "Year 5", "Year 6"]


def make_term(id=1, name="Term 1", year=2027, weeks=3, classes=(MON, TUE, KINDER), topics=None):
    return {"id": id, "name": name, "start": date(year, 2, 1), "weeks": weeks,
            "classes": list(classes), "topics": topics or {}}


def filled(terms, *lines, header=("Term", "Program", "Class year", "Only this day", "Week 1", "Week 2")):
    book = Workbook()
    book.active.append(["Year", 2027])
    book.active.append(header)
    for line in lines:
        book.active.append(line)
    out = io.BytesIO()
    book.save(out)
    return read_file(out.getvalue(), terms, PROGRAMS, YEARS)


def test_the_file_lists_the_centres_classes_and_reads_back_the_same():
    topics = {(MON, 1): "=Sums", (TUE, 1): "=Sums", (KINDER, 2): "Shapes"}
    terms = [make_term(topics=topics), make_term(2, "Term 2", weeks=2, topics={(MON, 1): "Ratios"})]
    contents = make_file("Sydney", terms)
    rows = [row[:7] for row in load_workbook(io.BytesIO(contents)).active.iter_rows(min_row=5, values_only=True)]
    assert rows == [
        ("Term", "Program", "Class year", "Only this day", "Week 1", "Week 2", "Week 3"),
        ("Term 1 2027", "Foundational", "Kindergarten", None, None, "Shapes", None),
        ("Term 1 2027", "OC", "Year 5", None, "=Sums", None, None),
        *[("Term 1 2027", SPARE, None, None, None, None, None)] * 3,
        ("Term 2 2027", "Foundational", "Kindergarten", None, None, None, None),
        # Monday and Tuesday differ, so each has its own line.
        ("Term 2 2027", "OC", "Year 5", "Monday", "Ratios", None, None),
        ("Term 2 2027", "OC", "Year 5", "Tuesday", None, None, None),
        *[("Term 2 2027", SPARE, None, None, None, None, None)] * 3,
    ]
    found = read_file(contents, terms, PROGRAMS, YEARS)
    assert found[1] == {"topics": topics, "new_classes": []}
    assert found[2]["topics"] == {(MON, 1): "Ratios"}


def test_a_line_is_for_every_day_and_one_with_a_day_wins():
    found = filled(
        [make_term()],
        ("Term 1", "oc", "Grade 5", "Tues", "Angles"),
        ("Term 1", "oc", "Grade 5", None, "Sums", "Ratios"),
    )
    assert found[1]["topics"] == {
        (MON, 1): "Sums", (MON, 2): "Ratios", (TUE, 1): "Angles", (TUE, 2): "Ratios"}


def test_a_class_that_is_not_listed_is_added_with_its_day():
    found = filled([make_term()], ("Term 1", "Selective", "Year 6", "Friday", "Sums"))
    new = ("Selective", "Year 6", "Friday")
    assert found[1] == {"topics": {(new, 1): "Sums"}, "new_classes": [new]}


def test_the_year_above_the_table_picks_between_two_first_terms():
    terms = [make_term(1, year=2026), make_term(2, year=2027)]
    assert list(filled(terms, ("Term 1", "OC", "Year 5", None, "Sums"))) == [2]
    assert list(filled(terms, ("Term 1 2026", "OC", "Year 5", None, "Sums"))) == [1]


@pytest.mark.parametrize("line, message", [
    (("Term 4", "OC", "Year 5", None, "Sums"), 'Line 3: "Term 4" is not one of the centre\'s terms'),
    (("Term 1", "Chess", "Year 5", None, "Sums"), "Chess Year 5 is not a program and year"),
    (("Term 1", "Selective", "Year 6", None, "Sums"), 'Write its day in "Only this day"'),
    (("Term 1", "OC", "Year 5", "Moonday", "Sums"), '"Moonday" is not a day'),
    (("Term 1", SPARE, None, None, "Sums"), "must be filled in"),
    (("Term 1", "OC", "Year 5", None, None, "Sums"), "has 1 weeks, so week 2"),
    (("Term 1", "OC", "Year 5"), "no topics in it"),
])
def test_a_mistake_is_explained(line, message):
    with pytest.raises(TopicsFileError) as error:
        filled([make_term(weeks=1)], line)
    assert message in str(error.value)


def test_a_repeated_line_is_refused():
    line = ("Term 1", "OC", "Year 5", None, "Sums")
    with pytest.raises(TopicsFileError, match="Line 4: repeats line 3"):
        filled([make_term()], line, line)


def test_other_files_are_refused():
    with pytest.raises(TopicsFileError, match="can't be opened"):
        read_file(b"Term,Program", [make_term()], PROGRAMS, YEARS)
    with pytest.raises(TopicsFileError, match="no column called Program"):
        filled([make_term()], header=("Term", "Class year", "Only this day", "Week 1"))


def test_copying_fills_only_empty_weeks():
    wednesday = ("oc", "Grade 5", "Wednesday")
    source = make_term(weeks=4, classes=[wednesday], topics={
        (wednesday, week): f"Topic {week}" for week in (1, 2, 4)})
    target = make_term(2, topics={(MON, 1): "Own topic"})
    assert topics_to_copy(source, target) == {
        # Week 4 is after the end of this term.
        "topics": {(MON, 2): "Topic 2", (TUE, 1): "Topic 1", (TUE, 2): "Topic 2"},
        "kept": 1, "without": [KINDER],
    }


def test_copying_prefers_the_same_day():
    source = make_term(topics={(MON, 1): "M1", (MON, 2): "M2", (TUE, 1): "T1"})
    copied = topics_to_copy(source, make_term(2))["topics"]
    assert copied == {(MON, 1): "M1", (MON, 2): "M2", (TUE, 1): "T1"}


def test_days_with_the_same_topics_share_a_line():
    lines = lines_of(make_term(classes=[TUE, MON]))
    assert lines == [{"program": "OC", "year": "Year 5", "days": ["Monday", "Tuesday"],
                      "all_days": True, "topics": ["", "", ""]}]
