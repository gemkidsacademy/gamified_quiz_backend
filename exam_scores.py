"""One meaning of Score and Accuracy for every exam report.

Score    = the student's marks: correct answers out of all the questions.
Accuracy = correct answers out of the questions the student attempted.
"""


def percent(part, whole):
    return round(part / whole * 100, 2) if whole else 0


def score_percent(correct, total_questions):
    return percent(correct, total_questions)


def accuracy_percent(correct, attempted):
    return percent(correct, attempted)


def was_attempted(response):
    """
    Whether the student answered. Some exams save a blank answer as wrong
    rather than as unmarked, so the chosen answer is checked as well.
    """
    if response.is_correct is None:
        return False
    if response.is_correct:
        return True
    if hasattr(response, "selected_option"):
        chosen = response.selected_option
    else:
        chosen = response.selected_answer
    return chosen is not None and str(chosen).strip() != ""


def count_answers(responses):
    responses = list(responses)
    attempted = sum(1 for r in responses if was_attempted(r))
    correct = sum(1 for r in responses if r.is_correct)
    return {
        "total": len(responses),
        "attempted": attempted,
        "correct": correct,
        "incorrect": attempted - correct,
        "not_attempted": len(responses) - attempted,
        "accuracy": accuracy_percent(correct, attempted),
        "score": score_percent(correct, len(responses)),
    }


def count_answers_by_topic(responses, no_topic="Unknown"):
    by_topic = {}
    for response in responses:
        by_topic.setdefault(response.topic or no_topic, []).append(response)
    return [
        {"topic": topic, **count_answers(rows)}
        for topic, rows in by_topic.items()
    ]
