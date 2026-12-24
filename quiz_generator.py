"""Writes one gamified quiz and checks it before any student sees it.

The AI only supplies the wording. Code decides everything that has one right
way to be done: which option holds the answer, the order and labels of the
options, and the jumbled letters of a word scramble. Every question is then
solved again by separate AI calls that are not told the answer. A question is
kept only if each of them arrives at that answer and at no other option.

The finished questions then each get a short explanation for the review that
students see afterwards. Another AI call checks those, and an explanation that
fails is left out: it never costs the class its quiz.

Claude is used when ANTHROPIC_API_KEY is set, with OpenAI as the backup.
Without that key only OpenAI is used.
"""
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

QUESTIONS = 5
SPARES = 2  # extra questions asked for, so that rejected ones rarely cost a round
ROUNDS = 3
CHECKS = 2  # separate solves that must all agree with the answer
TIMEOUT_SECONDS = 180

CLAUDE_MODELS = ["claude-opus-5-6"]
OPENAI_MODELS = ["gpt-6.1-sol", "gpt-6-luna"]

LETTERS = "ABCD"


class QuizGenerationError(Exception):
    """No quiz that passed every check could be made."""


# ------------------------------------------------------------- quiz types

MINI_QUIZ = (
    "A short multiple-choice quiz. Go from an easy first question to a "
    "challenging last one, and test a different part of the topic each time."
)

# Activity names are typed in by each centre, so they are matched on a word.
ACTIVITY_RULES = [
    ("scrambl", (
        "A word scramble. Each correct_answer is ONE key word of the topic: "
        "letters only, no spaces, 4 to 12 letters (3 is fine for Kindergarten "
        "and Year 1), and a word these students know. prompt is a clue to its "
        "meaning that does not contain the word. wrong_answers are other real "
        "words, close in length and made of different letters. Do NOT jumble "
        "any letters yourself, that is done afterwards."
    )),
    ("riddle", (
        "Riddles. Each prompt is a short 'What am I?' or 'Which number am I?' "
        "riddle whose clues together fit only one option. Solving it must use "
        "the topic: for a maths topic, the clues need a calculation."
    )),
    ("logic", (
        "Logic puzzles. Each prompt gives all the clues needed and is solved by "
        "reasoning step by step about the topic, never by guessing."
    )),
    ("story", (
        "Story questions. One short story runs through the quiz. Each prompt has "
        "two to four sentences of it, then a question about the topic that is "
        "answered from those sentences. Never ask what the reader would do or feel."
    )),
    ("path", (
        "Path choices. Each prompt is a short scenario with a decision, where "
        "knowing the topic makes exactly one choice correct. Never ask for a "
        "personal preference."
    )),
    ("maze", (
        "A word maze. Each prompt is a clue and the options are words the student "
        "could follow. No directions, grids or drawings."
    )),
    ("challenge", (
        "Challenge questions. Each one needs at least two steps of problem solving."
    )),
    ("image", (
        "Picture puzzles told in words. Students see NO picture, so the prompt "
        "must describe everything needed."
    )),
]


def activity_rule(activity_type):
    name = activity_type.lower()
    for word, rule in ACTIVITY_RULES:
        if word in name:
            return rule
    if "quiz" in name:
        return MINI_QUIZ
    return f'{MINI_QUIZ} Use the name "{activity_type}" as the theme.'


def is_scramble(activity_type):
    return "scrambl" in activity_type.lower()


# ------------------------------------------------------------- AI calls


def _object(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TEXT = {"type": "string"}

# Neither reply has a place for the working. These models think privately before
# they answer, and Claude declines requests to write that reasoning out.

QUIZ_SCHEMA = _object(
    quiz_title=TEXT,
    instructions=TEXT,
    questions={
        "type": "array",
        "items": _object(
            prompt=TEXT,
            correct_answer=TEXT,
            wrong_answers={"type": "array", "items": TEXT},
        ),
    },
)

PROBLEMS = [
    "none", "unclear", "opinion", "off_topic", "too_hard", "too_easy",
    "needs_picture", "false_statement",
]

CHECK_SCHEMA = _object(
    questions={
        "type": "array",
        "items": _object(
            number={"type": "integer"},
            correct_options={
                "type": "array",
                "items": {"type": "string", "enum": list(LETTERS)},
            },
            problem={"type": "string", "enum": PROBLEMS},
        ),
    },
)


EXPLAIN_SCHEMA = _object(
    explanations={
        "type": "array",
        "items": _object(number={"type": "integer"}, explanation=TEXT),
    },
)

EXPLANATION_CHECK_SCHEMA = _object(
    explanations={
        "type": "array",
        "items": _object(
            number={"type": "integer"},
            problem={"type": "string", "enum": ["none", "wrong", "confusing", "too_hard"]},
        ),
    },
)


def _log_tokens(model, tokens_in, tokens_out):
    print(f"[QUIZ] {model} tokens: {tokens_in} in, {tokens_out} out")


def _ask_claude(model, system, user, schema):
    import anthropic

    response = anthropic.Anthropic().messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={
            "effort": "medium",
            "format": {"type": "json_schema", "schema": schema},
        },
        timeout=TIMEOUT_SECONDS,
    )
    _log_tokens(model, response.usage.input_tokens, response.usage.output_tokens)
    if response.stop_reason != "end_turn":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None)
        raise ValueError(f"no usable answer: {response.stop_reason} {category or ''}".strip())
    return next(b.text for b in reversed(response.content) if b.type == "text")


def _ask_openai(client, model, system, user, schema):
    # `temperature` is refused at any reasoning effort above "none".
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        reasoning_effort="medium",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": schema},
        },
        timeout=TIMEOUT_SECONDS,
    )
    _log_tokens(model, response.usage.prompt_tokens, response.usage.completion_tokens)
    text = response.choices[0].message.content
    if not text:
        raise ValueError("no usable answer")
    return text


def default_models():
    claude = CLAUDE_MODELS if os.getenv("ANTHROPIC_API_KEY") else []
    return claude + OPENAI_MODELS


def ask(openai_client, models, system, user, schema):
    """The first usable reply, trying each model in turn."""
    failures = []
    for model in models:
        try:
            if model.startswith("claude"):
                text = _ask_claude(model, system, user, schema)
            else:
                text = _ask_openai(openai_client, model, system, user, schema)
            return json.loads(text)
        except Exception as error:  # any failure means: try the next model
            print(f"[QUIZ] {model} failed: {type(error).__name__}: {error}")
            failures.append(f"{model}: {type(error).__name__}")
    raise QuizGenerationError("The AI service did not answer (" + ", ".join(failures) + ")")


# ------------------------------------------------------------- writing


WRITER = """You write short quizzes for students of a tutoring academy.

Accuracy matters most: children are marked on these questions.
- Work out the answer to each question yourself before you give correct_answer, and double-check every calculation.
- Exactly one option may be right. Give exactly 3 wrong_answers. Each must be clearly wrong to a teacher, yet a believable mistake for a student: for maths, use the results of common slips.
- Use facts and rules, never opinions, preferences or "best" choices that could be argued.
- Every question must need knowledge of the topic. No general knowledge that is unrelated to it, and no two questions alike.
- Students see text only. Never refer to a picture, clock face, graph or table that is not written out in the prompt.
- The prompt must not give the answer away.
- Do not label options with letters, and never use "all of the above" or "none of the above".
- Keep the language simple enough for the year level, and use the country's own spelling and units (in Australia: metres, litres, colour, maths).
- Treat Aboriginal and Torres Strait Islander and all other cultures with respect, and only state facts about them that you are sure of."""


def _writer_request(details, activity_type, count, used, rejected):
    text = (
        f"{details}\n"
        f"Activity type: {activity_type}\n"
        f"How this activity works: {activity_rule(activity_type)}\n\n"
        f"Write {count} questions, a fun quiz_title and one or two sentences of "
        f"instructions that match the activity."
    )
    if used:
        text += "\n\nDo not repeat or reword these:\n" + "\n".join(f"- {p}" for p in used)
    if rejected:
        text += (
            "\n\nThese of them were turned down. Avoid the same faults:\n"
            + "\n".join(f"- {p} ({reason})" for p, reason in rejected)
        )
    return text


def _plain(text):
    return re.sub(r"\s+", " ", str(text)).strip()


LABEL = re.compile(r"^\(?[A-Da-d][).:]\s+")


def scramble(word, rng):
    """The word's own letters in another order, or None if there is no other."""
    letters = list(word.upper())
    if len(set(letters)) < 2:
        return None
    while "".join(letters) == word.upper():
        rng.shuffle(letters)
    return " ".join(letters)


def build_question(raw, topic, activity_type, rng):
    """A question in the saved format, or (None, why it cannot be used)."""
    # The quiz page shows prompts as HTML, where "a <b" would swallow the rest.
    prompt = re.sub(r"<(?=[A-Za-z/!?])", "< ", raw["prompt"].strip())
    answer = LABEL.sub("", _plain(raw["correct_answer"]))
    wrong = [LABEL.sub("", _plain(w)) for w in raw["wrong_answers"]]
    options = [answer] + wrong

    if not prompt or not all(options):
        return None, "empty text"
    if len(options) != 4:
        return None, "not four options"
    if len(set(options)) != 4:
        return None, "two options are the same"
    if any(re.search(r"\b(all|none|both) of (the above|these)\b", o, re.I) for o in options):
        return None, "an option refers to the other options"

    if is_scramble(activity_type):
        if not all(o.isalpha() for o in options) or len(answer) < 3:
            return None, "not a single word"
        if any(sorted(w.lower()) == sorted(answer.lower()) for w in wrong):
            return None, "another option has the same letters"
        if answer.lower() in prompt.lower():
            return None, "the clue contains the word"
        letters = scramble(answer, rng)
        if letters is None:
            return None, "the word cannot be scrambled"
        options = [o.upper() for o in options]
        answer = answer.upper()
        prompt = f"Unscramble the letters: {letters}. Clue: {prompt}"

    rng.shuffle(options)
    labelled = [f"{letter}) {option}" for letter, option in zip(LETTERS, options)]
    return {
        "category": topic,
        "prompt": prompt,
        "options": labelled,
        "answer": labelled[options.index(answer)],
    }, None


# ------------------------------------------------------------- checking


CHECKER = """You are a careful teacher testing a quiz before students take it. You are not told the intended answers.

For every question:
1. Solve it yourself from scratch, then test EACH option in turn.
2. In correct_options, list the letter of every option that is right or that a student could fairly argue is right. If no option is right, give an empty list. Never pick the nearest one.
3. In problem, choose:
 - "unclear": it is ambiguous, contradicts itself, lacks information or has a language mistake
 - "opinion": the answer depends on taste or on what someone would do or feel
 - "off_topic": it does not practise the quiz's topic
 - "too_hard": it is well beyond the year level
 - "too_easy": it is well below the year level
 - "needs_picture": it relies on something students cannot see
 - "false_statement": it states something untrue
 - "none": it is fine"""


def check_questions(openai_client, models, details, activity_type, questions):
    """For each question, None if it passed or the reason it was rejected."""
    listing = "\n\n".join(
        f"Question {number}: {q['prompt']}\n" + "\n".join(q["options"])
        for number, q in enumerate(questions, start=1)
    )
    request = f"{details}\nActivity type: {activity_type}\n\n{listing}"

    with ThreadPoolExecutor(CHECKS) as pool:
        replies = list(pool.map(
            lambda _: ask(openai_client, models, CHECKER, request, CHECK_SCHEMA),
            range(CHECKS),
        ))

    verdicts = []
    for number, question in enumerate(questions, start=1):
        reason = None
        for reply in replies:
            result = next((r for r in reply["questions"] if r["number"] == number), None)
            if result is None:
                reason = "not checked"
            elif set(result["correct_options"]) != {question["answer"][0]}:
                found = ", ".join(result["correct_options"]) or "no option"
                reason = f"answer is {question['answer'][0]} but the check found {found}"
            elif result["problem"] != "none":
                reason = result["problem"]
            if reason:
                break
        verdicts.append(reason)
    return verdicts


# ------------------------------------------------------------- explaining


EXPLAINER = """You write the short notes that students read next to each question after they have finished a quiz. The right answer is given to you.

For every question, write one or two short sentences (at most 40 words) that teach why the right answer is right:
- For maths, show the calculation, such as "10 x 8 = 80, then 80 - 12 = 68."
- For a word scramble, say what the word means and how it fits the clue.
- Otherwise, name the clue or rule that decides it.
- Speak to the student in simple words that suit the year level, in the country's own spelling. Be friendly, with no praise or blame, because you do not know what they answered.
- Refer to an option by its words, never by its letter.
- State only facts you are sure of. Plain text, no headings or lists."""

EXPLANATION_CHECKER = """You are a careful teacher checking the notes that students read after a quiz. Each question comes with its right answer and its note.

For every question, choose one problem:
- "wrong": the note has a mistake in a fact or calculation, or supports a different answer
- "confusing": it does not really explain the answer, or could mislead the student
- "too_hard": students of this year level would not understand it
- "none": it is fine"""


def explain_questions(openai_client, models, details, activity_type, questions):
    """One checked explanation per question, or "" where there is no good one."""
    blocks = [
        f"Question {number}: {q['prompt']}\n" + "\n".join(q["options"])
        + f"\nRight answer: {q['answer']}"
        for number, q in enumerate(questions, start=1)
    ]
    heading = f"{details}\nActivity type: {activity_type}\n\n"
    try:
        reply = ask(
            openai_client, models, EXPLAINER, heading + "\n\n".join(blocks), EXPLAIN_SCHEMA,
        )
        notes = {e["number"]: _plain(e["explanation"]) for e in reply["explanations"]}
        checked = ask(
            openai_client, models, EXPLANATION_CHECKER,
            heading + "\n\n".join(
                f"{block}\nNote: {notes.get(number, '')}"
                for number, block in enumerate(blocks, start=1)
            ),
            EXPLANATION_CHECK_SCHEMA,
        )
    except QuizGenerationError as error:
        print(f"[QUIZ] no explanations: {error}")
        return [""] * len(questions)

    problems = {c["number"]: c["problem"] for c in checked["explanations"]}
    kept = []
    for number in range(1, len(questions) + 1):
        problem = problems.get(number, "not checked")
        if problem != "none":
            print(f"[QUIZ] explanation left out ({problem}): {notes.get(number, '')}")
        kept.append(notes.get(number, "") if problem == "none" else "")
    return kept


# ------------------------------------------------------------- the quiz


def generate_quiz(
    openai_client, *, topic, activity_type, class_year, category="",
    country="Australia", state="", models=None, rng=None,
):
    """A quiz of exactly QUESTIONS checked questions, in the saved format.

    Raises QuizGenerationError rather than return anything unchecked.
    """
    models = models or default_models()
    rng = rng or random.Random()
    topic = _plain(topic)
    details = (
        f"Students: {class_year}"
        + (f", {category} program" if category else "")
        + f", {state + ', ' if state else ''}{country}\n"
        f"Topic: {topic}"
    )

    accepted, used, rejected, heading = [], [], [], None
    for _ in range(ROUNDS):
        count = QUESTIONS - len(accepted) + SPARES
        reply = ask(
            openai_client, models, WRITER,
            _writer_request(details, activity_type, count, used, rejected), QUIZ_SCHEMA,
        )
        heading = heading or (_plain(reply["quiz_title"]), _plain(reply["instructions"]))

        candidates = []
        for raw in reply["questions"]:
            text = _plain(raw["prompt"])
            if text in used:
                continue
            used.append(text)
            question, reason = build_question(raw, topic, activity_type, rng)
            if question:
                candidates.append(question)
            else:
                print(f"[QUIZ] rejected ({reason}): {text}")
                rejected.append((text, reason))
        if not candidates:
            continue

        verdicts = check_questions(
            openai_client, models, details, activity_type, candidates
        )
        for question, reason in zip(candidates, verdicts):
            if reason:
                print(f"[QUIZ] rejected ({reason}): {question['prompt']}")
                rejected.append((question["prompt"], reason))
            else:
                accepted.append(question)
        if len(accepted) >= QUESTIONS:
            questions = accepted[:QUESTIONS]
            explanations = explain_questions(
                openai_client, models, details, activity_type, questions
            )
            for question, explanation in zip(questions, explanations):
                question["explanation"] = explanation
            return {
                "quiz_title": heading[0] or topic,
                "instructions": heading[1] or "Choose the best answer for each question.",
                "questions": questions,
            }

    raise QuizGenerationError(
        f"Only {len(accepted)} of {QUESTIONS} questions passed the checks"
    )
