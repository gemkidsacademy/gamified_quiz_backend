"""Writes real quizzes with each AI, to compare them. Nothing is saved.

    OPENAI_API_KEY=... ANTHROPIC_API_KEY=... python scripts/try_quizzes.py

An AI without a key is skipped. TRY_ONLY=claude tries only names that start so.
This costs real money, a few dollars at most.
The topics are ones that went wrong in live quizzes in 2026.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quiz_generator import CLAUDE_MODELS, OPENAI_MODELS, QuizGenerationError, generate_quiz

QUIZZES = [
    ("Foundational", "Kindergarten", "Word scramble", "Time (analog)"),
    ("Foundational", "Kindergarten", "Logic puzzle", "Time (analog)"),
    ("Foundational", "Year 1", "Word scramble", "Skip Counting by 2s"),
    ("Foundational", "Year 2", "Riddle", "Use conjunctions (and, but, because, so) to join ideas"),
    ("Foundational", "Year 4", "Logic puzzle", "Measurement (Length, Mass, Capacity)"),
    ("Foundational", "Year 11", "Story based questions", "Narrative"),
    ("OC", "Year 3", "Word scramble", "Best-supported option selection"),
    ("Selective", "Year 5", "Riddle", "Area & perimeter of irregular and composite shapes"),
]


def main():
    models = []
    if os.getenv("ANTHROPIC_API_KEY"):
        models += CLAUDE_MODELS
    openai_client = None
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        openai_client = OpenAI()
        models += OPENAI_MODELS
    only = os.getenv("TRY_ONLY", "")
    models = [m for m in models if m.startswith(only)]
    if not models:
        sys.exit("Set OPENAI_API_KEY, ANTHROPIC_API_KEY or both.")

    failed = 0
    for model in models:
        for category, class_year, activity_type, topic in QUIZZES:
            print(f"\n=== {model} | {category} {class_year} | {activity_type} | {topic}", flush=True)
            started = time.time()
            try:
                quiz = generate_quiz(
                    openai_client, topic=topic, activity_type=activity_type,
                    category=category, class_year=class_year, state="NSW", models=[model],
                )
            except QuizGenerationError as error:
                failed += 1
                print(f"NO QUIZ: {error}")
                continue
            print(f"{quiz['quiz_title']} ({time.time() - started:.0f} seconds)")
            print(quiz["instructions"])
            for number, q in enumerate(quiz["questions"], start=1):
                print(f"{number}. {q['prompt']}\n   " + "   ".join(q["options"]))
                print(f"   Answer: {q['answer']}")
                print(f"   Why: {q['explanation'] or '(left out)'}")
    print(f"\n{failed} of {len(models) * len(QUIZZES)} quizzes could not be made.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
