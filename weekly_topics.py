"""The weekly topics file (Excel): one line per program and year, one column
per week, and any number of a centre's terms in one file.

A line is for every day the class runs. A line with a day in "Only this day"
is for that day alone and wins over the general one. The whole file is checked
before anything is saved, and an empty cell never removes a topic.

A term here is a dict: id, name, start (date), weeks (number), classes (list of
(program, year, day)) and topics ({((program, year, day), week): topic}).
"""
import io
import re
from collections import defaultdict
from typing import Dict, List

from academy_bookings import DAYS, tidy, year_number
from session_topics import MAX_PROBLEMS_SHOWN, TopicsFileError

COLUMNS = ("Term", "Program", "Class year", "Only this day")
SPARE_LINES = 3
SPARE = "(spare line)"


def same(first, second) -> bool:
    return tidy(first).lower() == tidy(second).lower()


def same_year(first, second) -> bool:
    """"Year 5" and "Grade 5" are the same year of school."""
    number = year_number(first)
    return number == year_number(second) if number is not None else same(first, second)


def term_label(term) -> str:
    """"Term 1 2027", because each year has its own Term 1."""
    name = term["name"]
    return name if re.search(r"\b20\d\d\b", name) else f"{name} {term['start'].year}"


def term_number(name):
    found = re.search(r"\d+", tidy(name))
    return int(found.group()) if found else None


def lines_of(term) -> List[dict]:
    """The term's classes, days with the same topics together."""
    days = defaultdict(list)
    for program, year, day in term["classes"]:
        days[program, year].append(day)
    order = {day: n for n, day in enumerate(DAYS)}
    lines = []
    for (program, year), its_days in sorted(
        days.items(), key=lambda item: (item[0][0].lower(), year_number(item[0][1]) or 0, item[0][1])
    ):
        by_topics = defaultdict(list)
        for day in sorted(its_days, key=lambda day: order.get(day, 7)):
            by_topics[tuple(
                term["topics"].get(((program, year, day), week), "") for week in range(1, term["weeks"] + 1)
            )].append(day)
        for topics, same_days in by_topics.items():
            lines.append({"program": program, "year": year, "days": same_days,
                          "all_days": len(by_topics) == 1, "topics": list(topics)})
    return lines


def make_file(centre_name: str, terms: List[dict]) -> bytes:
    """The file to fill in, with the centre's own classes and topics so far."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    book = Workbook()
    sheet = book.active
    sheet.title = "Weekly topics"
    weeks = max(term["weeks"] for term in terms)
    header = Font(bold=True, color="FFFFFF")
    dark, yellow, grey = (PatternFill("solid", fgColor=c) for c in ("4C1D95", "FFFBE6", "EEEEEE"))
    edge = Side(style="thin", color="D0D0D0")
    border = Border(left=edge, right=edge, top=edge, bottom=edge)

    def put(row, column, value, fill=None, font=None):
        cell = sheet.cell(row, column, value)
        if isinstance(value, str):
            cell.data_type = "s"  # a topic that starts with "=" is not a formula
        cell.border = border
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        if fill:
            cell.fill = fill
        if font:
            cell.font = font
        return cell

    sheet["A1"] = f"Weekly topics: {centre_name}"
    sheet["A1"].font = Font(bold=True, size=14)
    sheet["A2"] = (
        "Fill in the yellow cells. Leave a cell empty if you don't know it yet: "
        "an empty cell never removes a topic."
    )
    sheet["A3"] = (
        "A line is for every day the class runs. When one day needs different topics, use a spare "
        "line and write the day in \"Only this day\". Spare lines can stay empty."
    )
    top = 5
    for column, name in enumerate([*COLUMNS, *(f"Week {n}" for n in range(1, weeks + 1))], 1):
        put(top, column, name, dark, header)
    row = top
    for term in terms:
        for line in lines_of(term):
            # Days with their own topics each get a line.
            for day in [""] if line["all_days"] else line["days"]:
                row += 1
                for column, value in enumerate((term_label(term), line["program"], line["year"], day), 1):
                    put(row, column, value or None)
                for week in range(1, weeks + 1):
                    if week <= term["weeks"]:
                        put(row, 4 + week, line["topics"][week - 1] or None, yellow)
                    else:
                        put(row, 4 + week, None, grey)
        for _ in range(SPARE_LINES):
            row += 1
            put(row, 1, term_label(term))
            for column in range(2, 5 + weeks):
                put(row, column, None, yellow if column <= 4 + term["weeks"] else grey)
            put(row, 2, SPARE, yellow, Font(italic=True, color="808080"))

    for column, width in zip("ABCD", (12, 18, 14, 15)):
        sheet.column_dimensions[column].width = width
    for week in range(1, weeks + 1):
        sheet.column_dimensions[sheet.cell(top, 4 + week).column_letter].width = 26
    sheet.freeze_panes = sheet.cell(top + 1, 5)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def _find_term(name, year, terms):
    """The term with that name, or else the one with that number in the year."""
    exact = ([term for term in terms if same(term_label(term), name)]
             or [term for term in terms if same(term["name"], name)])
    number = term_number(name)
    found = exact or [term for term in terms if number and term_number(term["name"]) == number]
    if len(found) > 1 and year:
        found = [term for term in found if term["start"].year == year]
    return found[0] if len(found) == 1 else None


def read_file(contents: bytes, terms: List[dict], programs, years) -> Dict[int, dict]:
    """The topics in the file, as {term id: {"topics", "new_classes"}}.

    programs and years are the names the centre uses. A class that is not in
    the term's class list is new, and needs a day. Raises TopicsFileError,
    with a message for the person who uploaded the file, if any line is wrong.
    """
    from openpyxl import load_workbook

    try:
        book = load_workbook(io.BytesIO(contents), read_only=True, data_only=True)
        rows = [[tidy(cell) for cell in row] for row in book.worksheets[0].iter_rows(values_only=True)]
    except Exception:
        raise TopicsFileError("This file can't be opened. Please upload the weekly topics Excel file (.xlsx).")

    head = next((n for n, row in enumerate(rows) if row and same(row[0], COLUMNS[0])), None)
    names = [name.lower() for name in rows[head]] if head is not None else []
    missing = [name for name in COLUMNS if name.lower() not in names]
    week_columns = {}
    for place, name in enumerate(names):
        found = re.fullmatch(r"week ?(\d+)", name)
        if found:
            week_columns[place] = int(found.group(1))
    if missing or not week_columns:
        raise TopicsFileError(
            f"The file has no column called {', '.join(missing) or 'Week 1'}. "
            "Please start from the file you download here."
        )
    # A year in the lines above the table, such as "Year | 2027".
    year = next((int(cell) for row in rows[:head] for cell in row if re.fullmatch(r"20\d\d", cell)), None)

    problems, general, for_day, seen = [], {}, {}, {}
    new_classes = defaultdict(list)
    for number, row in enumerate(rows[head + 1:], head + 2):
        row = row + [""] * (len(names) - len(row))
        term_name, program, class_year, day = (row[names.index(name.lower())] for name in COLUMNS)
        topics = {week: row[place] for place, week in week_columns.items() if row[place]}
        if not topics:
            continue

        def problem(text):
            problems.append(f"Line {number}: {text}")

        program = "" if same(program, SPARE) else program
        if not (term_name and program and class_year):
            problem("the term, program and class year must be filled in.")
            continue
        term = _find_term(term_name, year, terms)
        if not term:
            problem(f"\"{term_name}\" is not one of the centre's terms. Add it under Academic Term first.")
            continue
        own_program = next((p for p in programs if same(p, program)), None)
        own_year = next((y for y in years if same_year(y, class_year)), None)
        if not own_program or not own_year:
            problem(f"{program} {class_year} is not a program and year of this centre.")
            continue
        own_day = next((d for d in DAYS if len(day) > 2 and d.lower().startswith(day.lower().rstrip("s."))), None)
        if day and not own_day:
            problem(f"\"{day}\" is not a day of the week.")
            continue
        late = [week for week in topics if not 1 <= week <= term["weeks"]]
        if late:
            problem(f"{term['name']} has {term['weeks']} weeks, so week {late[0]} can't have a topic.")
            continue
        key = (term["id"], own_program, own_year, own_day)
        if key in seen:
            problem(f"repeats line {seen[key]}.")
            continue
        seen[key] = number

        classes = [c for c in term["classes"] if same(c[0], own_program) and same_year(c[1], own_year)]
        if own_day:
            found = [c for c in classes if same(c[2], own_day)]
            if not found:
                found = [(own_program, own_year, own_day)]
                new_classes[term["id"]].append(found[0])
        else:
            found = classes
            if not found:
                problem(f"{own_program} {own_year} is not in the class list of {term['name']}. "
                        "Write its day in \"Only this day\" and it will be added.")
                continue
        target = for_day if own_day else general
        for cls in found:
            for week, topic in topics.items():
                target[term["id"], cls, week] = topic

    if problems:
        more = len(problems) - MAX_PROBLEMS_SHOWN
        shown = problems[:MAX_PROBLEMS_SHOWN] + ([f"And {more} more."] if more > 0 else [])
        raise TopicsFileError("\n".join(["Nothing was changed. Please fix the file:", *shown]))
    if not general and not for_day:
        raise TopicsFileError("Nothing was changed, because the file has no topics in it.")

    result = defaultdict(lambda: {"topics": {}, "new_classes": []})
    for (term_id, cls, week), topic in {**general, **for_day}.items():
        result[term_id]["topics"][cls, week] = topic
    for term_id, classes in new_classes.items():
        result[term_id]["new_classes"] = classes
    return dict(result)


def topics_to_copy(source: dict, target: dict) -> dict:
    """What another centre's term can fill in: empty weeks only.

    Classes match on program and year. The same day is used if the other
    centre has it, or else its day with the most topics. Returns the topics,
    how many weeks already had one, and the classes that got nothing.
    """
    by_class = defaultdict(dict)
    for (cls, week), topic in source["topics"].items():
        by_class[cls][week] = topic

    topics, kept, without = {}, 0, []
    for cls in target["classes"]:
        matches = [c for c in by_class if same(c[0], cls[0]) and same_year(c[1], cls[1])]
        if not matches:
            without.append(cls)
            continue
        best = max(matches, key=lambda c: (same(c[2], cls[2]), len(by_class[c]), c))
        for week, topic in by_class[best].items():
            if (cls, week) in target["topics"]:
                kept += 1
            elif 1 <= week <= target["weeks"]:
                topics[cls, week] = topic
    return {"topics": topics, "kept": kept, "without": without}


def class_names(classes) -> List[str]:
    return [" ".join(cls) for cls in classes]
