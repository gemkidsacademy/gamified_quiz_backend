"""Turns the AI marker's reply into a writing evaluation the reports can use.

The AI does not always follow the requested format, so a reply is checked, and
asked for again if it cannot be used. The readiness band is worked out from the
score here rather than taken from the AI's wording.
"""
import json
import re

MAX_WRITING_SCORE = 25
MAX_CATEGORY_SCORE = 5

CATEGORIES = {
    "audience_purpose_form": "Audience, Purpose and Form",
    "ideas_content": "Ideas and Content",
    "structure_organisation": "Structure and Organisation",
    "language_vocabulary": "Language and Vocabulary",
    "grammar_spelling_punctuation": "Grammar, Spelling and Punctuation",
}

JSON_FORMAT = """
REQUIRED JSON RESPONSE FORMAT:
{
  "overall_score": integer from 0 to 25,
  "categories": {
""" + ",\n".join(
    f'    "{key}": {{"score": integer from 0 to 5, '
    '"strengths": [2 to 3 short strings], "improvements": [2 to 3 short strings]}'
    for key in CATEGORIES
) + """
  },
  "teacher_feedback": "3 to 4 sentences"
}
"""


class MarkingError(Exception):
    """The AI gave no usable marks."""


def max_score(evaluation=None):
    """What an essay was marked out of.

    New NAPLAN and Selective essays keep their own maximum. All others are out of 25.
    """
    if isinstance(evaluation, dict):
        return evaluation.get("max_score") or MAX_WRITING_SCORE
    return MAX_WRITING_SCORE


def writing_percent(score, evaluation=None):
    """Writing is stored as marks; other subjects as a percentage."""
    return round((score or 0) / max_score(evaluation) * 100, 2)


def category_marks(evaluation):
    """(name, mark, highest mark, category) for each category of an essay."""
    categories = (evaluation or {}).get("categories") or {}
    if (evaluation or {}).get("max_score"):
        return [
            (item["label"], item["score"], item["max_score"], item)
            for item in categories.values()
        ]
    return [
        (label.replace(" and ", " & "), categories.get(key, {}).get("score", 0),
         MAX_CATEGORY_SCORE, categories.get(key, {}))
        for key, label in CATEGORIES.items()
    ]


def readiness_band(score, exam_name):
    if score >= 22:
        return f"Strong {exam_name} standard – very competitive"
    if score >= 18:
        return f"On track for {exam_name} with minor improvements"
    if score >= 14:
        return f"Developing – {exam_name} readiness needs strengthening"
    if score >= 10:
        return f"Below {exam_name} standard – significant improvement needed"
    return f"Well below {exam_name} standard at this stage"


def _score(value, maximum, name):
    try:
        score = int(float(value))
    except (TypeError, ValueError, OverflowError):
        raise MarkingError(f"{name} is not a number")
    if isinstance(value, bool) or not 0 <= score <= maximum:
        raise MarkingError(f"{name} is out of range")
    return score


def _comments(value, name):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise MarkingError(f"{name} is not a list")
    return [str(item) for item in value]


def read_json(reply):
    """Reads the AI's reply, with or without text around the JSON."""
    reply = reply or ""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise MarkingError("no JSON in the reply")
    try:
        return json.loads(reply[start:end + 1])
    except ValueError as error:
        raise MarkingError("the JSON cannot be read") from error


def read_categories(raw, rubric):
    """The marks for each category. rubric is {key: (label, highest mark)}."""
    given = raw.get("categories")
    if not isinstance(given, dict):
        raise MarkingError("categories are missing")

    categories = {}
    for key, (label, maximum) in rubric.items():
        item = given.get(key, given.get(label))
        if not isinstance(item, dict):
            raise MarkingError(f"{key} is missing")
        categories[key] = {
            "score": _score(item.get("score"), maximum, key),
            "strengths": _comments(item.get("strengths"), key),
            "improvements": _comments(item.get("improvements"), key),
        }
    return categories


def parse_evaluation(reply, exam_name):
    raw = read_json(reply)
    categories = read_categories(
        raw, {key: (label, MAX_CATEGORY_SCORE) for key, label in CATEGORIES.items()}
    )
    score = _score(raw.get("overall_score"), MAX_WRITING_SCORE, "overall_score")
    return {
        "overall_score": score,
        "selective_readiness_band": readiness_band(score, exam_name),
        "categories": categories,
        "teacher_feedback": str(raw.get("teacher_feedback") or ""),
    }


FEWEST_WORDS = 5
NOT_ATTEMPTED = (
    "No meaningful response was submitted. The student must attempt the task to receive a score."
)


def is_blank(essay_text):
    """Too short to mark. The essay may have formatting tags."""
    return len(re.sub(r"<[^>]*>", " ", essay_text or "").split()) < FEWEST_WORDS


def no_marks(rubric):
    return {
        key: {"score": 0, "strengths": [], "improvements": ["No writing to mark"]}
        for key in rubric
    }


def build_evaluation(rubric, categories, feedback, band, **details):
    """An evaluation that carries its own category names and highest marks."""
    return {
        **details,
        "overall_score": sum(item["score"] for item in categories.values()),
        "max_score": sum(maximum for _, maximum in rubric.values()),
        "selective_readiness_band": band,
        "categories": {
            key: {**categories[key], "label": label, "max_score": maximum}
            for key, (label, maximum) in rubric.items()
        },
        "teacher_feedback": feedback,
    }


def ask_until_marked(mark, attempts=3):
    """Calls mark() until the AI gives a reply that can be used."""
    for attempt in range(1, attempts + 1):
        try:
            return mark()
        except Exception as error:
            print(f"❌ Writing marking try {attempt} failed: {type(error).__name__}")
            last_error = error
    raise MarkingError("the AI gave no usable marks") from last_error


def mark_writing(ask, exam_name, attempts=3):
    return ask_until_marked(lambda: parse_evaluation(ask(), exam_name), attempts)
