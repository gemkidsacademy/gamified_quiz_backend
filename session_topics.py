"""Reads the weekly topics file (CSV) a centre admin uploads for a term.

The whole file is checked before anything is saved, so a mistake in it never
costs the centre the topics it already has.
"""
import csv
import io
from typing import Iterable, List, Tuple

COLUMNS = ("Category", "Class Year", "Class Day", "Session", "Topic")
MAX_PROBLEMS_SHOWN = 5


class TopicsFileError(ValueError):
    """The file can't be used. The message is for the person who uploaded it."""


def _text(contents: bytes) -> str:
    # Excel can put an invisible mark at the start, and saves dashes in its
    # own encoding.
    text = contents.decode("utf-8-sig", errors="replace")
    return text.replace("Ð", "-").replace("\ufffd", "-")


def read_topics(contents: bytes, classes: Iterable[Tuple[str, str, str]], weeks: int) -> List[dict]:
    """The topics in the file, one dict per class and session.

    classes are the (category, year, day) of the term's class list. Rows with
    an empty topic are left out. Raises TopicsFileError if any row is wrong.
    """
    reader = csv.DictReader(io.StringIO(_text(contents)))
    missing = [column for column in COLUMNS if column not in (reader.fieldnames or [])]
    if missing:
        raise TopicsFileError(
            f"The file has no column called {', '.join(missing)}. "
            "Please start from the downloaded template and save it as CSV."
        )

    known = {tuple(part.strip().lower() for part in names): names for names in classes}
    topics, seen, problems = [], {}, []
    for row in reader:
        line = reader.line_num
        category, year, day, session, topic = ((row[column] or "").strip() for column in COLUMNS)
        if not topic:
            continue
        names = known.get((category.lower(), year.lower(), day.lower()))
        if not names:
            problems.append(f"Line {line}: {category} {year} {day} is not in this term's class list.")
            continue
        if not session.isdecimal() or not 1 <= int(session) <= weeks:
            problems.append(f"Line {line}: session \"{session}\" is not a week from 1 to {weeks}.")
            continue
        key = (names, int(session))
        if key in seen:
            problems.append(f"Line {line}: repeats the class and session of line {seen[key]}.")
            continue
        seen[key] = line
        topics.append(dict(
            category=names[0], class_year=names[1], class_day=names[2],
            session=int(session), topic=topic,
        ))

    if problems:
        more = len(problems) - MAX_PROBLEMS_SHOWN
        shown = problems[:MAX_PROBLEMS_SHOWN] + ([f"And {more} more."] if more > 0 else [])
        raise TopicsFileError("\n".join(["Nothing was changed. Please fix the file:", *shown]))
    if not topics:
        raise TopicsFileError("Nothing was changed, because the file has no topics in it.")
    return topics
