"""Quizzes and exam questions the AI writes are for the centre's own country
and state, not one location for every centre. Runs like test_center_dates_api.py.
"""
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from test_center_dates_api import client, db, main  # noqa: F401  (fixtures)

ADDRESSES = {
    "SYD": "320 Annangrove Road, Rouse Hill NSW 2155",
    "MEL": "3 Scanlan Street, Bentleigh East VIC 3165",
    "DAL": "13113 Main St, Frisco, TX 75035",
}
PLACES = {
    "SYD": ("Australia", "New South Wales"),
    "MEL": ("Australia", "Victoria"),
    "DAL": ("United States", "Texas"),
}
each_place = pytest.mark.parametrize("code", PLACES)


@pytest.fixture
def centres(main, db):  # noqa: F811
    db.add(main.FranchiseLocation(country="Australia", state="Backup"))
    for code, address in ADDRESSES.items():
        db.query(main.Center).filter_by(center_code=code).one().address = address
    db.commit()


@each_place
def test_each_centre_has_its_own_place(main, db, centres, code):  # noqa: F811
    assert main.place_for_centre(db, f" {code.lower()} ") == PLACES[code]


def test_an_unknown_centre_uses_the_franchise_location(main, db, centres):  # noqa: F811
    assert main.place_for_centre(db, "NOPE") == ("Australia", "Backup")
    assert main.place_for_centre(db, None) == ("Australia", "Backup")


def test_no_location_at_all_still_gives_a_country(main, db):  # noqa: F811
    assert main.place_for_centre(db, "NOPE") == ("Australia", "")


@pytest.mark.parametrize("generator", [
    "generate_exam_questions_oc_thinking_skills",
    "generate_exam_questions_oc_mr",
    "generate_ai_questions_strict_Mathematical_Reasoning",
])
@each_place
def test_exam_questions_are_written_for_the_centre(
    main, db, centres, generator, code,  # noqa: F811
):
    question = {"question": "1 + 1?", "options": ["1", "2", "3", "4"], "correct": "B"}
    reply = SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content=json.dumps([question])))])
    quiz = SimpleNamespace(
        class_name="oc", class_year=5, subject="Maths", center_code=code,
        topics=[{"name": "Sums", "easy": {"enabled": True, "ai": 1, "db": 0}}])
    if generator.startswith("generate_ai"):
        chosen = {"topic_name": "Sums", "ai_count": 1}
    else:
        centre = db.query(main.Center).filter_by(center_code=code).one()
        chosen = {"center_id": centre.id}
    with mock.patch.object(main, "client") as ai:
        ai.chat.completions.create.return_value = reply
        assert len(getattr(main, generator)(quiz=quiz, db=db, **chosen)) == 1
    prompt = ai.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    country, state = PLACES[code]
    assert f"Students are in {state}, {country}." in prompt


@each_place
def test_quizzes_are_told_the_centres_place(main, db, centres, code):  # noqa: F811
    today = main.center_today(db, code)
    term = main.AcademicTerm(
        center_code=code, term_name="Term 1", start_date=today, end_date=today,
        number_of_weeks=1, is_active=True)
    db.add(term)
    db.flush()
    same = dict(center_code=code, term_id=term.id, term_name="Term 1")
    chosen = dict(category="selective", class_year="Year 5", class_day=today.strftime("%A"))
    db.add(main.ClassConfiguration(**same, **chosen))
    db.add(main.SessionTopic(**same, **chosen, session=1, topic="Sums"))
    db.add(main.ActivityType(**same, activity_name="Mini Quiz", is_enabled=True))
    db.commit()
    with mock.patch.object(main.quiz_generator, "generate_quiz") as generate:
        generate.return_value = {"questions": []}
        main.generate_weekly_quizzes(center_code=code, db=db)
    sent = generate.call_args.kwargs
    assert (sent["country"], sent["state"]) == PLACES[code]
