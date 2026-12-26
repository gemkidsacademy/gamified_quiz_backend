"""Teacher training against the real app and PostgreSQL. All people are made up."""
from datetime import date, datetime, timedelta

import pytest

import portal_world
from portal_world import NOW, clock_at, staff_login

import training

GOOD_CHECK = {"check_type": "Working with Children Check", "check_number": "WWC123", "check_expiry": "2030-01-01"}


@pytest.fixture
def world(main, client, people, mode, monkeypatch):  # noqa: F811
    db = people
    for table in training.TrainingBase.metadata.sorted_tables:
        db.execute(table.delete())
    db.add(main.AdminUser(username="HQ_boss", password="HQ-boss-pw", full_name="Bo Boss", role="SUPER_ADMIN"))
    db.commit()

    class World:
        def __init__(self):
            self.db = db
            self.teacher = staff_login(client, "SYD_teacher")
            self.vic = staff_login(client, "MEL_teacher")
            self.admin = staff_login(client, "SYD_admin")
            self.boss = staff_login(client, "HQ_boss")
            self.teacher_id = db.query(main.CenterTeacher).filter_by(username="SYD_teacher").one().id
            self.vic_id = db.query(main.CenterTeacher).filter_by(username="MEL_teacher").one().id

        def open(self):
            return self.boss.post("/training/open", open=True)

        def set_up(self, expect=200, who=None, teacher=None, **setup):
            body = {"courses": [], **GOOD_CHECK, **setup}
            return (who or self.admin).put(f"/training/teachers/{teacher or self.teacher_id}", expect, **body)

        def modules(self, who=None):
            return [m["id"] for m in (who or self.teacher).get("/training/me")["modules"]]

        def take(self, module, wrong=0, who=None, expect=200):
            who = who or self.teacher
            revision = who.get(f"/training/me/modules/{module}")["revision"]
            quiz = self.boss.get(f"/training/modules/{module}")["quiz"]
            answers = [q["wrong"][0] if n < wrong else q["right"] for n, q in enumerate(quiz)]
            return who.post(f"/training/me/modules/{module}/finish", expect, revision=revision, answers=answers)

        def finish_everything(self):
            for module in self.modules():
                assert self.take(module)["passed"]
            me = self.teacher.get("/training/me")
            return self.teacher.post("/training/me/agreement", name=" Sid ", agreed=me["agreement"])

        def on_page(self, teacher=None):
            page = self.admin.get("/training/centre", center_code="SYD")
            return next(t for t in page["teachers"] if t["id"] == (teacher or self.teacher_id))
    return World()


def test_teachers_see_nothing_until_head_office_opens_training(world):
    assert world.teacher.get("/training/me") == {"open": False}
    world.teacher.get("/training/me/modules/about", 404)
    world.set_up(courses=["course-oc"])  # an admin can prepare before that
    world.open()
    assert "course-oc" in world.modules()
    world.boss.post("/training/open", open=False)
    assert world.teacher.get("/training/me") == {"open": False}


def test_one_teacher_can_try_training_early(world, main):
    world.set_up(early=True)
    assert "about" in world.modules()
    assert world.take("about")["passed"] is True
    assert world.on_page()["early"] is True
    assert world.vic.get("/training/me") == {"open": False}
    # Saving without a word about it changes nothing; unticking hides it again.
    world.set_up()
    assert world.teacher.get("/training/me")["open"] is True
    world.set_up(early=False)
    assert world.teacher.get("/training/me") == {"open": False}
    # What they did is kept for when training opens.
    world.open()
    assert world.teacher.get("/training/me")["modules"][0]["done"] is True


def test_the_new_column_is_added_to_the_table_already_live(world, main):
    db = world.db
    world.set_up(courses=["course-oc"])
    db.rollback()
    db.execute(main.text("ALTER TABLE training_teachers DROP COLUMN early"))
    db.commit()
    training.add_missing_columns(main.engine)
    training.add_missing_columns(main.engine)
    assert (world.on_page()["courses"], world.on_page()["early"]) == (["course-oc"], False)


def test_modules_follow_the_state_the_courses_and_the_role(world):
    world.open()
    basics = ["students", "parents", "rules", "start-here", "quiz-check"]
    assert world.modules() == ["about", "safety-nsw", *basics, "exams-tools"]
    assert world.modules(world.vic) == ["about", "safety-vic", *basics, "exams-tools"]
    world.set_up(courses=["course-sel", "course-naplan"], relief_only=True)
    assert world.modules() == ["about", "course-naplan", "course-sel", "safety-nsw", *basics]
    world.teacher.get("/training/me/modules/safety-vic", 404)
    # The feature is not in Gem AI yet, so the module waits.
    world.teacher.get("/training/me/modules/feedback", 404)


def test_a_teacher_becomes_ready(world):
    world.open()
    me = world.teacher.get("/training/me")
    assert (me["ready"], me["missing"], me["check"]["status"]) == (False, ["courses"], "missing")
    world.teacher.post("/training/me/agreement", 400, name="Sid", agreed=me["agreement"])

    world.set_up(courses=["course-oc"], check_type=None, check_number=None, check_expiry=None)
    done = world.finish_everything()
    assert (done["left"], done["signed"], done["ready"]) == (0, "Sid", False)
    world.set_up(courses=["course-oc"])
    assert world.teacher.get("/training/me")["ready"] is True
    assert world.on_page()["ready"] is True

    # Another course is another module to finish, without signing again.
    world.set_up(courses=["course-oc", "course-sel"])
    assert world.on_page()["ready"] is False
    world.take("course-sel")
    assert world.on_page()["ready"] is True


def test_the_agreement_needs_every_line_and_a_name(world):
    world.open()
    world.set_up()
    for module in world.modules():
        world.take(module)
    lines = world.teacher.get("/training/me")["agreement"]
    world.teacher.post("/training/me/agreement", 400, name="Sid", agreed=lines[:-1])
    world.teacher.post("/training/me/agreement", 400, name="  ", agreed=lines)
    world.teacher.post("/training/me/agreement", name="Sid", agreed=lines)
    world.teacher.post("/training/me/agreement", name="Someone else", agreed=lines)
    assert world.teacher.get("/training/me")["signed"] == "Sid"


def test_four_of_five_pass_but_every_safety_answer_must_be_right(world):
    world.open()
    assert world.take("about", wrong=2) == {"passed": False, "correct": 3, "questions": 5, "pass_mark": 4}
    assert world.take("about", wrong=1)["passed"] is True
    assert world.take("safety-nsw", wrong=1)["passed"] is False
    assert world.take("safety-nsw")["passed"] is True
    # A later try that fails does not take a pass away.
    world.take("about", wrong=5)
    done = {m["id"]: m["score"] for m in world.teacher.get("/training/me")["modules"] if m["done"]}
    assert done == {"about": 80, "safety-nsw": 100}


def test_the_server_marks_the_quiz(world):
    world.open()
    module = world.teacher.get("/training/me/modules/about")
    assert all(set(q) == {"question", "options"} for q in module["quiz"])
    right = world.boss.get("/training/modules/about")["quiz"][0]
    url = "/training/me/modules/about"
    good = world.teacher.post(f"{url}/answer", revision=1, question=0, answer=right["right"])
    bad = world.teacher.post(f"{url}/answer", revision=1, question=0, answer=right["wrong"][0])
    assert (good["correct"], bad["correct"], bad["right"]) == (True, False, right["right"])
    world.teacher.post(f"{url}/answer", 404, revision=1, question=9, answer="x")
    world.teacher.post(f"{url}/finish", 400, revision=1, answers=["x"])


def test_checks_run_out(world, main):
    world.open()
    with clock_at(main, NOW):  # 10 February 2027 in Sydney
        for expiry, status, soon in (("2027-02-09", "expired", False), ("2027-02-10", "cleared", True),
                                     ("2027-04-11", "cleared", True), ("2027-04-12", "cleared", False)):
            world.set_up(check_expiry=expiry)
            check = world.on_page()["check"]
            assert (check["status"], check["ends_soon"]) == (status, soon), expiry


def test_safety_is_repeated_every_year(world, main):
    world.open()
    world.set_up()
    world.finish_everything()
    for row in world.db.query(training.TrainingResult):
        row.finished_at = datetime.utcnow() - timedelta(days=364)
    world.db.commit()
    assert world.on_page()["ready"] is True
    for row in world.db.query(training.TrainingResult):
        row.finished_at = datetime.utcnow() - timedelta(days=367)
    world.db.commit()
    assert [m["id"] for m in world.on_page()["modules"] if not m["done"]] == ["safety-nsw"]
    world.take("safety-nsw")
    assert world.on_page()["ready"] is True


def test_current_teachers_get_four_weeks_and_new_ones_none(world, main):
    db = world.db
    teacher = db.query(main.CenterTeacher).filter_by(id=world.teacher_id).one()
    teacher.created_at = datetime(2026, 1, 1)
    db.commit()
    world.open()
    settings = db.get(training.TrainingSettings, 1)
    settings.opened_at = datetime(2027, 2, 1, 0, 0)
    db.commit()
    with clock_at(main, NOW):
        assert (world.on_page()["deadline"], world.on_page()["late"]) == ("2027-03-01", False)
    with clock_at(main, NOW + timedelta(days=20)):
        assert world.on_page()["late"] is True
    teacher.created_at = datetime(2027, 2, 5)
    db.commit()
    assert world.on_page()["deadline"] is None


def test_the_opening_day_is_the_day_at_head_office(world, main):
    with clock_at(main, NOW):
        world.open()
    settings = world.db.get(training.TrainingSettings, 1)
    settings.opened_at = NOW.replace(tzinfo=None)  # 9 February in UTC
    world.db.commit()
    assert world.boss.get("/training/overview")["opened_at"] == "2027-02-10"


def test_courses_are_suggested_from_the_classes_a_teacher_has(world, main):
    db = world.db
    class_ = db.query(main.Class).filter_by(center_code="SYD").one()
    year = db.query(main.ClassYearExamModule).filter_by(center_code="SYD").one()
    db.add(main.ParentTeacherInterviewTeacherAllocation(
        center_code="SYD", event_id=1, teacher_id=world.teacher_id, class_id=class_.id, class_year_id=year.id))
    db.commit()
    assert world.on_page()["suggested"] == ["course-sel"]
    assert world.on_page()["courses"] is None


@pytest.mark.parametrize("name, year, state, course", [
    ("Selective", "Year 5", "Victoria", "course-vsel"),
    ("OC", "Year 4", "New South Wales", "course-oc"),
    ("NAPLAN", "Year 3", "Victoria", "course-naplan"),
    ("Foundational", "Year 6", "Victoria", "course-prim"),
    ("Foundational", "Kindergarten", "New South Wales", "course-prim"),
    ("Foundational", "Year 7", "Victoria", "course-high"),
    ("Foundational", "Year 11", "New South Wales", "course-hsc"),
    ("Robotics", "Year 5", "Victoria", None),
])
def test_course_of_a_class(name, year, state, course):
    assert training.course_of(name, year, state) == course


def test_setup_is_checked(world):
    world.set_up(400, courses=["course-vce"])  # Victoria's exam
    world.set_up(400, check_number="")
    world.set_up(400, check_expiry=None)
    world.set_up(400, check_type="Blue card")
    world.set_up(404, who=world.boss, teacher=9999)
    assert world.on_page()["courses"] is None


def test_who_may_do_what(world, client, mode):
    world.open()
    # With enforce, access_rules.py already turns families away from staff pages.
    student = 403 if mode == "enforce" else 401
    stranger = portal_world.Visitor(client)
    amy = portal_world.student_login(client, portal_world.AMY)
    for person, refused in ((stranger, 401), (amy, student), (world.admin, 401), (world.boss, 401)):
        person.get("/training/me", refused)
    for person, refused in ((stranger, 401), (amy, student), (world.teacher, 401)):
        person.get("/training/centre", refused, center_code="SYD")
        world.set_up(refused, who=person)
        person.get("/training/overview", refused)
        person.post("/training/open", refused, open=False)
        person.get("/training/modules/about", refused)
    world.admin.get("/training/centre", 403, center_code="MEL")
    world.set_up(403, teacher=world.vic_id)
    world.admin.get("/training/overview", 403)
    world.admin.get("/training/modules/about", 403)
    module = world.boss.get("/training/modules/about")
    world.admin.put("/training/modules/about", 403, **module)
    world.boss.get("/training/centre", center_code="MEL")
    world.set_up(who=world.boss, teacher=world.vic_id, courses=["course-vce"])


def test_head_office_changes_a_module(world):
    world.open()
    world.take("about")
    module = world.boss.get("/training/modules/about")
    module["quiz"][0]["question"] = "A new question?"
    changed = world.boss.put("/training/modules/about", **module)
    assert (changed["revision"], changed["quiz"][0]["question"]) == (2, "A new question?")
    assert world.teacher.get("/training/me/modules/about")["quiz"][0]["question"] == "A new question?"
    # Someone in the middle of the old quiz starts again, and an old pass stays.
    world.teacher.post("/training/me/modules/about/finish", 409, revision=1, answers=["x"] * 5)
    assert world.teacher.get("/training/me")["modules"][0]["done"] is True
    world.boss.put("/training/modules/about", 409, **module)

    world.boss.put("/training/modules/about", **{**changed, "ask_again": True})
    assert world.teacher.get("/training/me")["modules"][0]["done"] is False
    world.take("about")
    # A small fix afterwards does not ask again.
    world.boss.put("/training/modules/about", **world.boss.get("/training/modules/about"))
    assert world.teacher.get("/training/me")["modules"][0]["done"] is True


def test_a_module_appears_when_its_feature_is_live(world):
    world.open()
    module = world.boss.get("/training/modules/feedback")
    assert module["live"] is False
    world.boss.put("/training/modules/feedback", **{**module, "live": True})
    assert "feedback" in world.modules()


def test_mistakes_in_a_module_are_explained(world):
    module = world.boss.get("/training/modules/about")

    def refused(**change):
        response = world.boss.put("/training/modules/about", 400, **{**module, **change})
        return response["detail"]
    question = module["quiz"][0]
    assert "Question 1 has the same answer twice" in refused(quiz=[{**question, "wrong": [question["right"]]}])
    assert "Question 1 has an empty box" in refused(quiz=[{**question, "why": " "}])
    part = {"heading": "Rules", "kind": "table", "rows": [["Do", "Don't"], ["Smile"]]}
    assert "Every line of \"Rules\" needs 2 parts" in refused(guide=[part])
    assert "\"Rules\" is empty" in refused(guide=[{**part, "kind": "list", "rows": [[" "]]}])


@pytest.mark.parametrize("module", training.MODULES)
def test_the_first_modules_are_complete(module):
    content = training.MODULES[module]
    edit = training.ModuleEdit(**{**content, "live": True, "revision": 1})
    cleaned = training.clean_module(edit)
    assert cleaned["guide"] == content["guide"] and cleaned["quiz"] == content["quiz"]
    assert len(content["quiz"]) == (10 if module.startswith("course-") else 5)
    for question in content["quiz"]:
        assert question["right"] not in question["wrong"] and len(set(question["wrong"])) == len(question["wrong"])


def test_a_new_edition_of_a_module_has_its_own_number(world):
    """A teacher with the old Opportunity Class quiz still open is asked to start again."""
    world.set_up(courses=["course-oc"])
    world.open()
    assert world.teacher.get("/training/me/modules/course-oc")["revision"] == 2
    world.teacher.post("/training/me/modules/course-oc/answer", 409, revision=1, question=0, answer="No")


def test_a_state_without_a_safety_page_is_never_ready(world, main):
    centre = world.db.query(main.Center).filter_by(center_code="SYD").one()
    centre.time_zone = "America/Chicago"
    world.db.commit()
    world.open()
    world.set_up(check_type="Background check")
    page = world.admin.get("/training/centre", center_code="SYD")
    assert (page["has_safety"], page["courses"]) == (False, [])
    assert page["teachers"][0]["missing"] == ["safety"]
    assert page["teachers"][0]["ready"] is False
