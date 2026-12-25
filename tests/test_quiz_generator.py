"""Only questions whose marked answer is right reach the students.

The bad questions here are ones that were live in September to November 2026.
"""
import random
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import quiz_generator
from fake_quiz_ai import FakeAI, question, sums
from quiz_generator import QuizGenerationError, activity_rule, build_question, generate_quiz


@pytest.fixture(autouse=True)
def no_claude_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def make(ai, activity_type="Mini Quiz", topic="Sums", **more):
    return generate_quiz(
        ai, topic=topic, activity_type=activity_type, class_year="Year 5", **more
    )


def assert_well_formed(quiz):
    assert set(quiz) == {"quiz_title", "instructions", "questions"}
    assert len(quiz["questions"]) == 5
    for q in quiz["questions"]:
        assert set(q) == {"category", "prompt", "options", "answer", "explanation"}
        assert [o[:3] for o in q["options"]] == ["A) ", "B) ", "C) ", "D) "]
        assert len({o[3:] for o in q["options"]}) == 4
        assert q["options"].count(q["answer"]) == 1


def test_a_good_quiz_has_five_questions_with_the_right_answers():
    quiz = make(FakeAI(sums(7)))
    assert_well_formed(quiz)
    for n, q in enumerate(quiz["questions"]):
        assert q["answer"][3:] == str(n + 100)


def test_the_right_answer_is_not_always_in_the_same_place():
    quiz = make(FakeAI(sums(7)), rng=random.Random(1))
    assert len({q["answer"][0] for q in quiz["questions"]}) > 1


BAD = [
    # Marked 30 km/h, though 40 km/h was there.
    question("A car travels at 60 km/h and a bike at 20 km/h. How much faster is the car?",
             "30 km/h", "40 km/h", "50 km/h", "20 km/h", right=["40 km/h"]),
    # 120 cm is 1.2 m, which was not offered.
    question("Lucy's ribbon is 120 centimetres long. How many metres is that?",
             "1.35 metres", "12 metres", "0.12 metres", "1200 metres", right=[]),
    # Two joining words fit.
    question("I love ice cream, ____ I eat it every day!",
             "and", "but", "because", "so", right=["and", "so"]),
]


@pytest.mark.parametrize("bad", BAD, ids=["wrong answer", "answer missing", "two answers"])
def test_a_question_marked_wrongly_is_left_out(bad):
    quiz = make(FakeAI([bad] + sums(6)))
    assert_well_formed(quiz)
    assert bad.raw["prompt"] not in [q["prompt"] for q in quiz["questions"]]


@pytest.mark.parametrize("problem", [p for p in quiz_generator.PROBLEMS if p != "none"])
def test_a_question_with_another_problem_is_left_out(problem):
    prompt = sums(1)[0].raw["prompt"]
    quiz = make(FakeAI(sums(7), problems={prompt: problem}))
    assert prompt not in [q["prompt"] for q in quiz["questions"]]


def test_rejected_questions_are_replaced_in_another_round():
    ai = FakeAI(BAD + sums(4), sums(3, start=50))
    quiz = make(ai)
    assert_well_formed(quiz)
    second_request = ai.requests[3]["messages"][-1]["content"]
    assert "Write 3 questions" in second_request
    assert BAD[0].raw["prompt"] in second_request
    assert "(answer is" in second_request  # and why it was turned down


def test_a_repeated_question_is_used_once():
    quiz = make(FakeAI(sums(3) + sums(3), sums(4, start=50)))
    assert len({q["prompt"] for q in quiz["questions"]}) == 5


def test_no_quiz_rather_than_an_unchecked_one():
    with pytest.raises(QuizGenerationError, match="0 of 5 questions passed"):
        make(FakeAI(BAD))


def test_the_checker_is_not_told_the_answer_and_runs_twice():
    ai = FakeAI(sums(7))
    make(ai)
    checks = ai.requests[1:3]  # after them come the explanations
    assert quiz_generator.CHECKS == 2 and len(ai.requests) == 5
    for check in checks:
        assert "correct_answer" not in str(check["messages"])


def test_one_checker_disagreeing_is_enough():
    ai = FakeAI(sums(7))
    honest, calls = ai.check, []

    def check(text):
        calls.append(text)
        result = honest(text)
        if len(calls) == 2:
            result[0]["correct_options"] = []
        return result

    ai.check = check
    assert "What is 0 + 100?" not in [q["prompt"] for q in make(ai)["questions"]]


# ------------------------------------------------------------- building


def built(q, activity_type="Mini Quiz"):
    return build_question(q.raw, "Topic", activity_type, random.Random(1))


@pytest.mark.parametrize("bad", [
    question("Q", "1", "1", "2", "3"),
    question("Q", "1", "2", "3"),
    question("Q", "1", "2", "3", ""),
    question("Q", "All of the above", "2", "3", "4"),
])
def test_broken_options_are_refused(bad):
    assert built(bad)[0] is None


def test_letters_the_ai_adds_to_options_are_replaced():
    q, _ = built(question("Q", "B) 24 cm", "A) 12 cm", "C) 18 cm", "D) 8 cm"))
    assert sorted(o[3:] for o in q["options"]) == ["12 cm", "18 cm", "24 cm", "8 cm"]
    assert q["answer"][3:] == "24 cm"


def test_options_may_differ_only_in_capitals_or_punctuation():
    q, _ = built(question("Which is correct?", "It is Monday.", "It is monday.",
                          "it is Monday.", "It is Monday"))
    assert q["answer"][3:] == "It is Monday."


def test_a_less_than_sign_cannot_hide_text_on_the_page():
    q, _ = built(question("If x <y, which is true?", "a", "b", "c", "d"))
    assert "x < y" in q["prompt"]


@pytest.mark.parametrize("word", ["CLOCK", "hour", "creation", "add"])
def test_scrambled_letters_always_belong_to_the_word(word):
    """Live quizzes had CLOCK as OCLCKA and CREATION as RTEAICN."""
    for seed in range(30):
        q, reason = build_question(
            question("It helps you.", word, "tables", "purple", "window").raw,
            "Time", "Word scramble", random.Random(seed),
        )
        assert reason is None
        letters = q["prompt"].split(": ")[1].split(".")[0].replace(" ", "")
        assert sorted(letters) == sorted(word.upper())
        assert letters != word.upper()
        assert q["answer"][3:] == word.upper()


@pytest.mark.parametrize("bad", [
    question("A clue", "12 legs", "ten", "six", "two"),      # not a word
    question("A clue", "listen", "silent", "tables", "window"),  # same letters
    question("A clock ticks", "clock", "tables", "window", "purple"),
])
def test_words_that_do_not_work_as_a_scramble_are_refused(bad):
    assert built(bad, "Word scramble")[0] is None


def test_a_whole_scramble_quiz():
    words = ["minute", "second", "hour", "clock", "watch", "alarm", "today"]
    batch = [question(f"Clue number {n}.", w, "tables", "window", "purple")
             for n, w in enumerate(words)]
    quiz = make(FakeAI(batch), activity_type="Word scramble", topic="Time")
    assert_well_formed(quiz)
    assert all(q["prompt"].startswith("Unscramble the letters: ") for q in quiz["questions"])


def test_each_activity_name_in_use_has_its_own_rule():
    names = ["Logic puzzle", "Mini Quiz", "Riddle", "Story based questions",
             "Word scramble", "story + question", "Quiz"]
    rules = [activity_rule(name) for name in names]
    assert len(set(rules)) == 5
    assert rules[1] == rules[6] and rules[3] == rules[5]
    assert "Space race" in activity_rule("Space race")


# ------------------------------------------------------------- which AI


def test_the_next_model_is_tried_when_one_fails():
    ai = FakeAI(sums(7), broken_models=[quiz_generator.OPENAI_MODELS[0]])
    assert_well_formed(make(ai))


def test_all_models_failing_is_reported():
    ai = FakeAI(sums(7), broken_models=quiz_generator.OPENAI_MODELS)
    with pytest.raises(QuizGenerationError, match="did not answer"):
        make(ai)


def test_no_model_that_openai_switches_off_in_january_2027():
    assert not [m for m in quiz_generator.OPENAI_MODELS if m.startswith(("gpt-4o", "gpt-4.1"))]


def test_openai_requests_leave_out_temperature():
    ai = FakeAI(sums(7))
    make(ai)
    assert all("temperature" not in r for r in ai.requests)


def test_claude_is_used_first_once_its_key_is_set(monkeypatch):
    assert quiz_generator.default_models() == quiz_generator.OPENAI_MODELS
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert quiz_generator.default_models()[0].startswith("claude")

    ai = FakeAI(sums(7))
    with mock.patch.object(quiz_generator, "_ask_claude", side_effect=RuntimeError) as claude:
        assert_well_formed(make(ai))  # OpenAI is the backup
    assert claude.call_count == 5  # writing, 2 checks, explaining, checking that


def test_the_ai_is_not_asked_to_write_out_its_reasoning():
    """Claude declined all 8 trial quizzes of 24 December 2026 over this."""
    ai = FakeAI(sums(7))
    make(ai)
    for request in ai.requests:
        assert "working" not in str(request["response_format"])
        assert "step by step" not in request["messages"][0]["content"]


@pytest.mark.parametrize("stop_reason, category", [
    ("max_tokens", None), ("refusal", "reasoning_extraction"),
])
def test_an_unfinished_claude_reply_is_not_used(stop_reason, category):
    anthropic = pytest.importorskip("anthropic")
    reply = SimpleNamespace(
        stop_reason=stop_reason, content=[],
        stop_details=SimpleNamespace(category=category),
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    with mock.patch.object(anthropic, "Anthropic") as client:
        client.return_value.messages.create.return_value = reply
        with pytest.raises(ValueError, match=category or stop_reason):
            quiz_generator._ask_claude("claude-opus-5-6", "s", "u", {})


# ------------------------------------------------------------- explanations


def test_an_explanation_that_fails_its_check_is_left_out():
    quiz = make(FakeAI(sums(7), bad_notes={3: "wrong"}))
    assert [q["explanation"] for q in quiz["questions"]] == [
        "Because of rule 1.", "Because of rule 2.", "", "Because of rule 4.", "Because of rule 5.",
    ]


def test_a_quiz_is_kept_when_no_explanations_can_be_written():
    ai = FakeAI(sums(7))
    reply = ai.reply

    def down(**request):
        if "explanations" in request["response_format"]["json_schema"]["schema"]["properties"]:
            raise RuntimeError("AI is down")
        return reply(**request)

    ai.chat.completions.create.side_effect = down
    quiz = make(ai)
    assert_well_formed(quiz)
    assert [q["explanation"] for q in quiz["questions"]] == [""] * 5
