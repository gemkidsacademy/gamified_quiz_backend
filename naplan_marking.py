"""
Marking rules for the NAPLAN Numeracy, Language Conventions and Reading exams.

Everything here is plain Python (no database), so the exam and the homework
version of each subject mark answers in exactly the same way and the rules can
be tested on their own.
"""

import ast
import json
import re
from fractions import Fraction

NUMERACY = "numeracy"
LANGUAGE_CONVENTIONS = "language_conventions"

# Pages that send the option's words. Other choice questions send its letter.
CHOICES_SENT_AS_TEXT = {
    NUMERACY: {5},
    LANGUAGE_CONVENTIONS: {1, 5},
}
CHOICE_TYPES = {1, 5, 6}


# ------------------------------------------------------------------
# Reading saved values
# ------------------------------------------------------------------

def parse_saved_value(value):
    """
    Lists and objects are sometimes saved as text, either as JSON or in
    Python's style ("['B', 'D']"). Plain text and numbers come back unchanged.
    """
    if not isinstance(value, str):
        return value

    text = value.strip()
    if text[:1] not in ("[", "{"):
        return value

    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except (ValueError, SyntaxError):
            continue
    return value


def unwrap_correct_answer(value):
    """Correct answers can be saved as B, {"value": "B"} or the text of either."""
    value = parse_saved_value(value)
    if isinstance(value, dict) and "value" in value:
        value = parse_saved_value(value["value"])
    return value


def is_blank(answer):
    """True when the student gave no answer, including lists with only gaps."""
    if answer is None:
        return True
    if isinstance(answer, str):
        return answer.strip() == ""
    if isinstance(answer, (list, tuple)):
        return all(is_blank(item) for item in answer)
    if isinstance(answer, dict):
        return all(is_blank(item) for item in answer.values())
    return False


def as_list(value):
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def count_correct_choices(correct_answer):
    """How many options a "choose two/three" question needs."""
    return len([x for x in as_list(unwrap_correct_answer(correct_answer)) if not is_blank(x)])


def add_select_counts(page_questions, exam_questions):
    """
    Tell the exam page how many options may be ticked, without sending it the
    correct answers.
    """
    counts = {}
    for q in exam_questions or []:
        if q.get("question_type") != 2:
            continue
        correct = q.get("correct_answer") or (q.get("exam_bundle") or {}).get("correct_answer")
        counts[str(q.get("question_id") or q.get("id"))] = count_correct_choices(correct)

    result = []
    for q in page_questions:
        count = counts.get(str(q.get("question_id") or q.get("id")))
        result.append({**q, "select_count": count} if count else q)
    return result


# ------------------------------------------------------------------
# Comparing
# ------------------------------------------------------------------

def clean_text(value):
    """Straight quotes and single spaces. Capital letters are kept."""
    text = str(value)
    for curly, straight in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(curly, straight)
    return " ".join(text.split())


def same_text(a, b):
    return clean_text(a).lower() == clean_text(b).lower()


def same_word(a, b):
    """A word clicked in a sentence, without the punctuation next to it."""
    punctuation = " .,!?;:"
    return clean_text(a).lower().strip(punctuation) == clean_text(b).lower().strip(punctuation)


def parse_number(value):
    """3.50, 1/2, 1 1/2, -4, 1,000, 1 000, $5 and 50% as exact numbers."""
    if isinstance(value, bool) or value is None:
        return None

    text = str(value).strip().replace("\u2212", "-").replace("\u2013", "-")
    text = text.replace("$", "").rstrip("%").strip()

    if re.fullmatch(r"-?\d{1,3}([, ]\d{3})+(\.\d+)?", text):
        text = text.replace(",", "").replace(" ", "")

    mixed = re.fullmatch(r"(-?)(\d+) (\d+)/(\d+)", text)
    try:
        if mixed:
            sign, whole, top, bottom = mixed.groups()
            number = int(whole) + Fraction(int(top), int(bottom))
            return -number if sign else number
        if re.fullmatch(r"-?\d+ ?/ ?\d+", text):
            return Fraction(text.replace(" ", ""))
        if re.fullmatch(r"-?(\d+\.?\d*|\.\d+)", text):
            return Fraction(text)
    except ZeroDivisionError:
        pass
    return None


def same_number(a, b):
    left, right = parse_number(a), parse_number(b)
    if left is None or right is None:
        return same_text(a, b)
    return left == right


def same_items(student, correct, ordered):
    """Same list of answers. Gaps count as wrong when the order matters."""
    student = ["" if is_blank(x) else clean_text(x).lower() for x in as_list(student)]
    correct = [clean_text(x).lower() for x in as_list(correct)]
    if not correct:
        return False
    if ordered:
        return student == correct
    return sorted(x for x in student if x) == sorted(correct)


# ------------------------------------------------------------------
# Numeracy and Language Conventions
# ------------------------------------------------------------------

def _option_key(options, value, text_first):
    """The letter of the option that value names, by its letter or its words."""
    text = clean_text(value)

    by_letter = next((k for k in options if str(k) == text), None)
    if by_letter is None:
        by_letter = next((k for k in options if str(k).upper() == text.upper()), None)
    by_text = next((k for k, v in options.items() if clean_text(v) == text), None)

    order = (by_text, by_letter) if text_first else (by_letter, by_text)
    return next((k for k in order if k is not None), None)


def _mark_choice(subject, question_type, options, student, correct):
    """Returns (is_correct, correct answer in the form the page shows)."""
    correct = as_list(correct)[0] if as_list(correct) else None
    if correct is None:
        return False, None

    if not isinstance(options, dict) or not options:
        # Older Language Conventions pages send picture 0, 1, 2 for A, B, C.
        if question_type == 6 and str(student).isdigit() and not str(correct).isdigit():
            student = chr(ord("A") + int(student))
        return same_text(student, correct), correct

    if question_type == 6 and str(student).isdigit() and str(student) not in options:
        keys = list(options)
        student = keys[int(student)] if int(student) < len(keys) else student

    sent_as_text = question_type in CHOICES_SENT_AS_TEXT[subject]
    # Correct answers are saved as the letter, whatever the page sends.
    correct_key = _option_key(options, correct, text_first=False)
    student_key = _option_key(options, student, text_first=sent_as_text)
    if correct_key is None:
        return same_text(student, correct), correct

    shown = options[correct_key] if sent_as_text else correct_key
    if student_key is None:
        return False, shown
    if student_key == correct_key:
        return True, shown
    # Two options with exactly the same words are the same answer.
    same_words = clean_text(options[student_key]) == clean_text(options[correct_key])
    return sent_as_text and same_words, shown


def matching_pairs(student_answer):
    """
    [{"left": .., "right": ..}] from either format the matching page sends:
    that same list, or {"pair-1-left": .., "pair-1-right": ..}.
    """
    student_answer = parse_saved_value(student_answer)

    if isinstance(student_answer, list):
        return [
            {"left": p["left"], "right": p["right"]}
            for p in student_answer
            if isinstance(p, dict) and p.get("left") and p.get("right")
        ]

    if not isinstance(student_answer, dict):
        return []

    numbers = sorted({k.split("-")[1] for k in student_answer if k.startswith("pair-")})
    pairs = [
        {
            "left": student_answer.get(f"pair-{n}-left"),
            "right": student_answer.get(f"pair-{n}-right"),
        }
        for n in numbers
    ]
    return [p for p in pairs if p["left"] and p["right"]]


def same_pairs(student, correct):
    """The order of the pairs, and of the two sides, does not matter."""
    def tidy(pairs):
        return {
            tuple(sorted((clean_text(p["left"]), clean_text(p["right"]))))
            for p in pairs
        }
    return bool(correct) and tidy(student) == tidy(correct)


def mark_answer(subject, question, student_answer):
    """
    Mark one Numeracy or Language Conventions answer.

    Returns (is_correct, selected_option, correct_option), the last two as the
    text to save. selected_option is None when the question was left blank.
    """
    question_type = question.get("question_type")
    correct = unwrap_correct_answer(question.get("correct_answer"))
    student = parse_saved_value(student_answer)

    if question_type == 8:
        student = matching_pairs(student)

    blank = is_blank(student)
    is_correct = False

    if question_type == 8:
        is_correct = same_pairs(student, matching_pairs(correct))
    elif question_type == 9:
        is_correct = same_items(student, correct, ordered=True)
    elif question_type == 2:
        is_correct = same_items(student, correct, ordered=False)
    elif question_type in CHOICE_TYPES:
        is_correct, correct = _mark_choice(
            subject, question_type, question.get("options"), student, correct
        )
    elif question_type == 7:
        is_correct = same_word(student, correct)
    elif question_type == 3:
        is_correct = same_number(student, correct)
    elif question_type == 4 and subject == NUMERACY:
        # "3 kg" and "3kg" are the same answer. In Language Conventions a
        # missing space is a spelling mistake.
        is_correct = same_number(student, correct) or same_text(
            clean_text(student).replace(" ", ""), clean_text(correct).replace(" ", "")
        )
    else:
        is_correct = same_text(student, correct)

    if blank:
        selected_option = None
    elif isinstance(student, (list, dict)):
        selected_option = json.dumps(student)
    else:
        selected_option = str(student)

    return bool(is_correct and not blank), selected_option, str(correct)


# ------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------

def _reading_blocks(question):
    return (question.get("exam_bundle") or {}).get("question_blocks") or []


def reading_question_id(question):
    return str(
        question.get("question_id") or question.get("id") or question.get("passage_id")
    )


def extract_matching_answers(question):
    """The accepted extracts for each match, or None for other questions."""
    for block in _reading_blocks(question):
        if block.get("type") == "extract_matching":
            return [as_list(q.get("correct")) for q in block.get("questions") or []]
    return None


def reading_correct_answer(question):
    matches = extract_matching_answers(question)
    if matches is not None:
        return [accepted[0] if accepted else None for accepted in matches]

    correct = question.get("correct_answer") or (
        question.get("exam_bundle") or {}
    ).get("correct_answer")
    if not correct:
        for block in _reading_blocks(question):
            if block.get("type") == "word_select" and block.get("correct_answers"):
                return block["correct_answers"][0]
    return unwrap_correct_answer(correct)


def reading_student_answer(question, answers):
    """
    The page sends each match of an extract question on its own, as
    "<question id>_0", "<question id>_1" and so on. Put them back in the order
    of the question, whichever one the student answered first.
    """
    qid = reading_question_id(question)
    matches = extract_matching_answers(question)
    if matches is None or qid in answers:
        return parse_saved_value(answers.get(qid))
    return [answers.get(f"{qid}_{i}") for i in range(len(matches))]


def mark_extract_matches(question, student_answer):
    """Right or wrong for each match of an extract question."""
    student = as_list(student_answer)
    results = []
    for i, accepted in enumerate(extract_matching_answers(question) or []):
        answer = student[i] if i < len(student) else None
        results.append(
            not is_blank(answer) and any(same_text(answer, a) for a in accepted)
        )
    return results


def mark_reading_answer(question, answers):
    """
    Mark one Reading question from everything the page sent. An extract
    question is one mark, given when every match is right.

    Returns (is_correct, selected_option, correct_option) as mark_answer does.
    """
    student = reading_student_answer(question, answers)
    correct = reading_correct_answer(question)

    if is_blank(student):
        return False, None, str(correct)

    if extract_matching_answers(question) is not None:
        results = mark_extract_matches(question, student)
        is_correct = bool(results) and all(results)
    elif isinstance(correct, list) and (isinstance(student, list) or len(correct) == 1):
        # Only "choose two/three" can be answered in any order. True/false
        # rows and the gaps of a sentence each have their own answer.
        is_correct = same_items(
            student, correct, ordered=question.get("question_type") != 2
        )
    elif isinstance(correct, list) or isinstance(student, list) or correct is None:
        is_correct = False
    elif question.get("question_type") == 7:
        is_correct = same_word(student, correct)
    else:
        is_correct = same_text(student, correct)

    return is_correct, str(student), str(correct)


def reading_review_answer(question, selected_option, is_correct):
    """The student's saved answer in the shape the review page reads."""
    answer = parse_saved_value(selected_option)
    if question and isinstance(answer, list) and extract_matching_answers(question) is not None:
        is_correct = mark_extract_matches(question, answer)
    return {"answer": answer, "is_correct": is_correct}


# ------------------------------------------------------------------
# Numeracy and Language Conventions reviews
# ------------------------------------------------------------------

def _parse_review_value(value):
    """Lists, numbers and pairs as themselves, anything else as its text."""
    if not isinstance(value, str):
        return value
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
    return value


def add_review_answers(questions, responses):
    """
    Put the saved mark and correct answer on each question of a review, and
    return the student's answers by question id.
    """
    types = {str(q.get("id")): q.get("question_type") for q in questions}
    saved = {str(r.q_id): r for r in responses}

    student_answers = {}
    for qid, r in saved.items():
        if r.selected_option is None:
            # The matching and ordering pages expect a list, even when empty.
            student_answers[qid] = [] if types.get(qid) in (8, 9) else None
            continue
        try:
            student_answers[qid] = json.loads(r.selected_option)
        except ValueError:
            student_answers[qid] = (
                _parse_review_value(r.selected_option)
                if types.get(qid) in (8, 9, 10)
                else r.selected_option
            )

    for q in questions:
        r = saved.get(str(q.get("id")))
        if r is None:
            continue
        q["correct_answer"] = (
            _parse_review_value(r.correct_option)
            if q.get("question_type") in (8, 9, 10)
            else r.correct_option
        )
        q["is_correct"] = r.is_correct

    return student_answers
