"""
Keeps the answer key on the server until an exam has been handed in.

Plain Python with no database, so it can be tested on its own.
"""

import functools

ANSWER_KEYS = {"correct", "correct_answer", "correct_answers", "correct_option"}


def without_answers(value):
    """A copy of value with the answer key left out, however deep it sits."""
    if isinstance(value, dict):
        return {k: without_answers(v) for k, v in value.items() if k not in ANSWER_KEYS}
    if isinstance(value, (list, tuple)):
        return [without_answers(v) for v in value]
    return value


def hide_answers(endpoint):
    """For endpoints a student calls during an exam. Goes under @app.post or @app.get."""
    @functools.wraps(endpoint)
    def wrapped(*args, **kwargs):
        return without_answers(endpoint(*args, **kwargs))
    return wrapped


# The skill each kind of Reading section tests, as saved with a result. Shown
# to parents with the underscores as spaces.
READING_TOPICS = {
    "main_idea": "main_idea",
    "main_idea_and_summary": "main_idea",
    "comparative_analysis": "comparative_analysis",
    "gapped_text": "gapped_text",
    "literary": "literary_analysis",
    "literary_analysis": "literary_analysis",
    "literary_appreciation": "literary_analysis",
    "dropdown_cloze": "dropdown_cloze",
    "cloze": "dropdown_cloze",
    "extract_matching": "extract_matching",
}

READING_LABELS = {
    "main_idea": "Main Idea and Summary",
    "comparative_analysis": "Comparative Analysis",
    "gapped_text": "Gapped Text",
    "literary_analysis": "Literary Analysis",
    "dropdown_cloze": "Dropdown Cloze",
    "extract_matching": "Extract Matching",
}


def reading_topic(section):
    for key in ("question_type", "topic"):
        name = "_".join(str(section.get(key) or "").lower().split())
        if name in READING_TOPICS:
            return READING_TOPICS[name]
    return "other"


def reading_label(section):
    return READING_LABELS.get(reading_topic(section), "Other")
