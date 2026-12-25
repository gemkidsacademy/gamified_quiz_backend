"""What a student receives of a gamified quiz, and when.

While a quiz is open the page gets only what it shows: the questions and their
options. The right answers, the score and the explanations are sent once the
last question has been answered. The student, parent and guest endpoints in
main.py all use these functions, so they behave the same.
"""
from datetime import datetime

from fastapi import HTTPException

SHOWN_WHILE_OPEN = ("category", "prompt", "options")


def open_quiz(quiz_json):
    """The quiz as a student may see it before finishing. Anything that is not
    named here stays on the server, so a new field is private by default."""
    return {
        "quiz_title": quiz_json.get("quiz_title", ""),
        "instructions": quiz_json.get("instructions", ""),
        "questions": [
            {key: question[key] for key in SHOWN_WHILE_OPEN if key in question}
            for question in quiz_json.get("questions", [])
        ],
    }


def _right(question, selected):
    return bool(selected) and selected.strip() == question.get("answer", "").strip()


def review(quiz_json, answers):
    """Every question with the student's answer, the right one and why."""
    return [
        {
            "question_number": index + 1,
            "prompt": question.get("prompt", ""),
            "selected_option": answers.get(str(index), ""),
            "correct_answer": question.get("answer", ""),
            "is_correct": _right(question, answers.get(str(index), "")),
            # Quizzes made before December 2026 have none.
            "explanation": question.get("explanation", ""),
        }
        for index, question in enumerate(quiz_json.get("questions", []))
    ]


def record_answer(attempt, quiz_json, question_index, selected_option):
    """Saves one answer on the attempt and returns the reply for the page.

    The caller commits. The score is always counted again from all answers, so
    answering a question twice (after a page reload) cannot count twice.
    """
    questions = quiz_json.get("questions", [])
    if not 0 <= question_index < len(questions):
        raise HTTPException(status_code=400, detail="Invalid question index.")
    if attempt.is_completed:
        raise HTTPException(status_code=400, detail="This quiz has already been completed.")

    answers = dict(attempt.answers_json or {})
    answers[str(question_index)] = (selected_option or "").strip()
    attempt.answers_json = answers
    attempt.current_score = sum(
        _right(question, answers.get(str(index))) for index, question in enumerate(questions)
    )
    reply = {
        "completed": False,
        "answered_questions": len(answers),
        "total_questions": attempt.total_questions,
        "message": "Answer saved.",
    }
    if len(answers) < attempt.total_questions:
        return reply

    attempt.is_completed = True
    attempt.completed_at = datetime.utcnow()
    if attempt.started_at:
        attempt.time_taken_seconds = int(
            (attempt.completed_at - attempt.started_at).total_seconds()
        )
    return {
        **reply,
        "completed": True,
        "current_score": attempt.current_score,
        "message": "Quiz completed.",
        "review": review(quiz_json, answers),
    }


def finished_quiz(attempt, quiz_json, message):
    """The reply when a student opens a quiz they have already finished."""
    return {
        "already_attempted": True,
        "completed": True,
        "current_score": attempt.current_score,
        "total_questions": attempt.total_questions,
        "message": message,
        "review": review(quiz_json, attempt.answers_json or {}),
    }
