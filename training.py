"""Teacher training: guides, short quizzes, the teacher agreement and each
teacher's safety check.

What a teacher takes is worked out from their centre and their courses. The
modules come from training_content.json; head office can change them on the
Gem AI portal, and those changes are kept in the database.

The endpoints check who is signed in themselves, whatever AUTH_MODE is.
"""
import copy
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import JSON, Boolean, Column, Date, DateTime, Integer, String, text
from sqlalchemy.orm import declarative_base

from academy_time import local_date, local_today
from auth import request_claims

TrainingBase = declarative_base()

MODULES = {m["id"]: m for m in json.loads(
    Path(__file__).with_name("training_content.json").read_text(encoding="utf-8"))}

# Teachers who had a login before training opened get this long to finish.
DAYS_FOR_CURRENT_TEACHERS = 28
# Work safety is repeated every year.
SAFETY_LASTS = timedelta(days=365)
# How early an admin hears that a check is running out.
EXPIRY_WARNING = timedelta(days=60)

AGREEMENT = [
    "I have finished the modules for my centre and courses.",
    "I will follow Gem's rules on behaviour, privacy and safety.",
    "I know who to call if I am worried about a child.",
    "I will tell the centre if my check, registration or details change.",
]
CHECKS = {
    "New South Wales": ["Working with Children Check"],
    "Victoria": ["Working with Children Check", "VIT teacher registration"],
    "Queensland": ["Blue card", "Exemption card"],
}
OTHER_CHECKS = ["Background check"]


class TrainingSettings(TrainingBase):
    __tablename__ = "training_settings"

    id = Column(Integer, primary_key=True)  # always 1
    opened_at = Column(DateTime)  # empty until head office opens training


class TrainingModule(TrainingBase):
    """Head office's own version of a module."""
    __tablename__ = "training_modules"

    module_id = Column(String, primary_key=True)
    content = Column(JSON, nullable=False)
    live = Column(Boolean, nullable=False)
    # Goes up with every change, so nobody is marked against an older quiz.
    revision = Column(Integer, nullable=False)
    # Only passes from this revision on count.
    pass_from = Column(Integer, nullable=False)
    changed_by = Column(String, nullable=False)
    changed_at = Column(DateTime, nullable=False)


class TrainingTeacher(TrainingBase):
    __tablename__ = "training_teachers"

    teacher_id = Column(Integer, primary_key=True, autoincrement=False)
    courses = Column(JSON)  # empty until an admin has chosen them
    relief_only = Column(Boolean, nullable=False, default=False)
    check_type = Column(String)
    check_number = Column(String)
    check_expiry = Column(Date)
    check_by = Column(String)
    check_at = Column(DateTime)
    # Sees training before it is open to every teacher, to try it out.
    early = Column(Boolean, nullable=False, default=False, server_default="false")
    signed_name = Column(String)
    signed_at = Column(DateTime)


def add_missing_columns(engine):
    """create_all does not add columns to a table that already exists."""
    with engine.begin() as connection:
        connection.execute(text(
            "ALTER TABLE training_teachers ADD COLUMN IF NOT EXISTS early BOOLEAN NOT NULL DEFAULT false"))


class TrainingResult(TrainingBase):
    """One finished quiz."""
    __tablename__ = "training_results"

    id = Column(Integer, primary_key=True)
    teacher_id = Column(Integer, nullable=False, index=True)
    module_id = Column(String, nullable=False)
    revision = Column(Integer, nullable=False)
    correct = Column(Integer, nullable=False)
    questions = Column(Integer, nullable=False)
    passed = Column(Boolean, nullable=False)
    finished_at = Column(DateTime, nullable=False)


Text = Field(min_length=1, max_length=2000)


class GuidePart(BaseModel):
    heading: str = Field("", max_length=200)
    kind: Literal["text", "list", "steps", "table", "say", "numbers"]
    rows: List[List[str]] = Field(min_length=1, max_length=60)


class Question(BaseModel):
    question: str = Text
    right: str = Text
    wrong: List[str] = Field(min_length=1, max_length=4)
    why: str = Text


class ModuleEdit(BaseModel):
    revision: int
    title: str = Field(min_length=1, max_length=120)
    summary: str = Field(max_length=300)
    minutes: int = Field(ge=1, le=120)
    guide: List[GuidePart] = Field(min_length=1, max_length=40)
    quiz: List[Question] = Field(min_length=1, max_length=20)
    live: bool
    ask_again: bool = False


class Answer(BaseModel):
    revision: int
    question: int
    answer: str


class Answers(BaseModel):
    revision: int
    answers: List[str]


class Signature(BaseModel):
    name: str = Field(max_length=120)
    agreed: List[str]


class TeacherSetup(BaseModel):
    courses: List[str]
    relief_only: bool = False
    early: Optional[bool] = None  # left out: stays as it is
    check_type: Optional[str] = None
    check_number: Optional[str] = Field(None, max_length=60)
    check_expiry: Optional[date] = None


class Open(BaseModel):
    open: bool


def pass_mark(module) -> int:
    """All of the safety questions, or else four in five."""
    questions = len(module["quiz"])
    return questions if module.get("safety_for") else -(-questions * 4 // 5)


def is_offered(module, country, state) -> bool:
    where = module["course"]["states"]
    return country == "Australia" if where == "Australia" else state in where


def modules_for(modules, state, courses, relief_only) -> List[dict]:
    """The modules one teacher takes, in order."""
    return [m for m in modules.values() if m["live"] and (
        m["id"] in (courses or []) if m.get("course")
        else m["safety_for"] == state if m.get("safety_for")
        else not (relief_only and m.get("class_teachers_only")))]


def course_of(class_name, year_name, state) -> Optional[str]:
    """The course module that goes with a class in Gem AI."""
    name = (class_name or "").lower()
    digits = "".join(c for c in year_name or "" if c.isdigit())
    if "naplan" in name:
        return "course-naplan"
    if "selective" in name:
        return "course-vsel" if state == "Victoria" else "course-sel"
    if name.strip() == "oc" or "opportunity" in name:
        return "course-oc"
    if "foundation" in name:
        if int(digits or 0) >= 11:
            return "course-vce" if state == "Victoria" else "course-hsc"
        return "course-high" if int(digits or 0) >= 7 else "course-prim"
    return None


def load_modules(db) -> Dict[str, dict]:
    changed = {row.module_id: row for row in db.query(TrainingModule)}
    modules = {}
    for module_id, original in MODULES.items():
        row = changed.get(module_id)
        module = {**copy.deepcopy(original), "live": original.get("live", True),
                  "revision": original.get("revision", 1), "pass_from": 1}
        if row:
            module.update(row.content, live=row.live, revision=row.revision, pass_from=row.pass_from)
        modules[module_id] = module
    return modules


def progress(teacher, setup, results, modules, place, time_zone, opened_at) -> dict:
    """Where one teacher stands. results are that teacher's passes."""
    country, state = place or ("", "")
    today = local_today(time_zone)
    setup = setup or TrainingTeacher(teacher_id=teacher.id, relief_only=False)
    mine = modules_for(modules, state, setup.courses, setup.relief_only)
    rows = []
    for module in mine:
        passes = [r for r in results if r.module_id == module["id"] and r.revision >= module["pass_from"]]
        last = max(passes, key=lambda r: r.finished_at, default=None)
        repeat = None
        if last and module.get("safety_for"):
            repeat = local_date(last.finished_at, time_zone) + SAFETY_LASTS
        rows.append({
            "id": module["id"], "title": module["title"], "summary": module["summary"],
            "minutes": module["minutes"], "section": module["section"],
            "done": bool(last) and (repeat is None or repeat > today),
            "score": round(100 * last.correct / last.questions) if last else None,
            "repeat_by": repeat,
        })
    left = sum(not row["done"] for row in rows)
    safety = any(module.get("safety_for") for module in mine)
    if not setup.check_expiry:
        check = "missing"
    else:
        check = "expired" if setup.check_expiry < today else "cleared"
    missing = []
    if setup.courses is None:
        missing.append("courses")
    if not safety:
        missing.append("safety")
    # The agreement says that every module is finished, so it waits for that.
    can_sign = not left and not missing
    # Someone who signed and then gets a new module finishes it without
    # signing again.
    ready = can_sign and bool(setup.signed_at) and check == "cleared"
    deadline = None
    if opened_at and (not teacher.created_at or teacher.created_at < opened_at):
        deadline = local_date(opened_at, time_zone) + timedelta(days=DAYS_FOR_CURRENT_TEACHERS)
    return {
        "id": teacher.id, "name": teacher.full_name, "modules": rows, "left": left, "missing": missing,
        "relief_only": bool(setup.relief_only), "early": bool(setup.early), "courses": setup.courses,
        "signed": setup.signed_name, "can_sign": can_sign, "ready": ready, "deadline": deadline,
        "late": bool(deadline and deadline < today and not (can_sign and setup.signed_at)),
        "check": {
            "status": check, "type": setup.check_type, "number": setup.check_number,
            "expiry": setup.check_expiry,
            "ends_soon": check == "cleared" and setup.check_expiry - today <= EXPIRY_WARNING,
        },
    }


def clean_module(edit: ModuleEdit) -> dict:
    """The new words, without empty lines. Raises 400 with what to fix."""
    guide = []
    for number, part in enumerate(edit.guide, 1):
        rows = [[cell.strip() for cell in row] for row in part.rows]
        rows = [row for row in rows if any(row)]
        columns = {"text": 1, "list": 1, "steps": 1, "say": 2, "numbers": 2}.get(part.kind) or len(rows[0] if rows else [])
        name = part.heading.strip() or f"Part {number}"
        if not rows:
            raise HTTPException(status_code=400, detail=f"\"{name}\" is empty.")
        # Only a table may have an empty cell.
        if any(len(row) != columns or (part.kind != "table" and not all(row)) for row in rows):
            raise HTTPException(status_code=400, detail=(
                f"Every line of \"{name}\" needs {columns} parts, with | between them."
                if columns > 1 else f"A line of \"{name}\" has a | that does not belong there."))
        guide.append({"heading": part.heading.strip(), "kind": part.kind, "rows": rows})
    quiz = []
    for number, item in enumerate(edit.quiz, 1):
        question = {"question": item.question.strip(), "right": item.right.strip(),
                    "wrong": [w.strip() for w in item.wrong if w.strip()], "why": item.why.strip()}
        options = [question["right"], *question["wrong"]]
        if not all(question.values()):
            raise HTTPException(status_code=400, detail=f"Question {number} has an empty box.")
        if len({o.lower() for o in options}) < len(options):
            raise HTTPException(status_code=400, detail=f"Question {number} has the same answer twice.")
        quiz.append(question)
    if not edit.title.strip():
        raise HTTPException(status_code=400, detail="The module needs a title.")
    return {"title": edit.title.strip(), "summary": edit.summary.strip(), "minutes": edit.minutes,
            "guide": guide, "quiz": quiz}


def create_router(session_factory, Teacher, Centre, place_of, require_centre_admin, require_super_admin, classes_of):
    """place_of(centre) is (country, state) or None. classes_of(db, centre
    code) is {teacher id: [(class name, year name), ...]}."""
    router = APIRouter(prefix="/training")

    def session():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def opened(db):
        row = db.get(TrainingSettings, 1)
        return row.opened_at if row else None

    def can_see(db, teacher) -> bool:
        setup = db.get(TrainingTeacher, teacher.id)
        return bool(opened(db) or (setup and setup.early))

    def signed_in_teacher(request: Request, db=Depends(session)):
        claims = request_claims(request) or {}
        teacher = None
        if claims.get("kind") == "teacher":
            teacher = db.query(Teacher).filter(Teacher.username == claims["sub"]).first()
        if not teacher:
            raise HTTPException(status_code=401, detail="Please sign in again")
        return teacher

    def standings(db, centre, teachers) -> List[dict]:
        ids = [t.id for t in teachers]
        setups = {s.teacher_id: s for s in db.query(TrainingTeacher).filter(TrainingTeacher.teacher_id.in_(ids))}
        passes = {}
        for row in db.query(TrainingResult).filter(TrainingResult.teacher_id.in_(ids), TrainingResult.passed):
            passes.setdefault(row.teacher_id, []).append(row)
        modules, opened_at = load_modules(db), opened(db)
        place, zone = place_of(centre), centre.time_zone if centre else None
        return [progress(t, setups.get(t.id), passes.get(t.id, []), modules, place, zone, opened_at)
                for t in teachers]

    def standing(db, teacher) -> dict:
        centre = db.query(Centre).filter(Centre.center_code == teacher.center_code).first()
        return standings(db, centre, [teacher])[0]

    def my_module(db, teacher, module_id) -> dict:
        if not can_see(db, teacher):
            raise HTTPException(status_code=404, detail="Training is not open yet.")
        if module_id not in [m["id"] for m in standing(db, teacher)["modules"]]:
            raise HTTPException(status_code=404, detail="This module is not part of your training.")
        return load_modules(db)[module_id]

    def same_revision(module, revision):
        if module["revision"] != revision:
            raise HTTPException(status_code=409, detail="This quiz has just been updated. Please start it again.")

    # ---- Teachers ----

    @router.get("/me")
    def me(teacher=Depends(signed_in_teacher), db=Depends(session)):
        if not can_see(db, teacher):
            return {"open": False}
        return {"open": True, "agreement": AGREEMENT, **standing(db, teacher)}

    @router.get("/me/modules/{module_id}")
    def read_module(module_id: str, teacher=Depends(signed_in_teacher), db=Depends(session)):
        """The guide and the questions, without saying which answer is right."""
        module = my_module(db, teacher, module_id)
        return {
            **{key: module[key] for key in ("id", "title", "summary", "guide", "sources", "revision")},
            "pass_mark": pass_mark(module),
            "quiz": [{"question": q["question"], "options": sorted([q["right"], *q["wrong"]])}
                     for q in module["quiz"]],
        }

    @router.post("/me/modules/{module_id}/answer")
    def check_answer(module_id: str, data: Answer, teacher=Depends(signed_in_teacher), db=Depends(session)):
        """Says whether one answer is right, and why. Nothing is saved."""
        module = my_module(db, teacher, module_id)
        same_revision(module, data.revision)
        if not 0 <= data.question < len(module["quiz"]):
            raise HTTPException(status_code=404, detail="This question does not exist.")
        question = module["quiz"][data.question]
        return {"correct": data.answer == question["right"], "right": question["right"], "why": question["why"]}

    @router.post("/me/modules/{module_id}/finish")
    def finish_quiz(module_id: str, data: Answers, teacher=Depends(signed_in_teacher), db=Depends(session)):
        module = my_module(db, teacher, module_id)
        same_revision(module, data.revision)
        if len(data.answers) != len(module["quiz"]):
            raise HTTPException(status_code=400, detail="Please answer every question.")
        correct = sum(a == q["right"] for a, q in zip(data.answers, module["quiz"]))
        passed = correct >= pass_mark(module)
        db.add(TrainingResult(
            teacher_id=teacher.id, module_id=module_id, revision=module["revision"], correct=correct,
            questions=len(module["quiz"]), passed=passed, finished_at=datetime.utcnow()))
        db.commit()
        return {"passed": passed, "correct": correct, "questions": len(module["quiz"]),
                "pass_mark": pass_mark(module)}

    def setup_of(db, teacher_id) -> TrainingTeacher:
        row = db.get(TrainingTeacher, teacher_id)
        if not row:
            row = TrainingTeacher(teacher_id=teacher_id, relief_only=False)
            db.add(row)
        return row

    @router.post("/me/agreement")
    def sign(data: Signature, teacher=Depends(signed_in_teacher), db=Depends(session)):
        if not can_see(db, teacher) or not standing(db, teacher)["can_sign"]:
            raise HTTPException(status_code=400, detail="Please finish every module first.")
        if data.agreed != AGREEMENT or not data.name.strip():
            raise HTTPException(status_code=400, detail="Please tick every line and type your name.")
        row = setup_of(db, teacher.id)
        if not row.signed_at:
            row.signed_name, row.signed_at = data.name.strip(), datetime.utcnow()
            db.commit()
        return me(teacher, db)

    # ---- Centre admins ----

    def centre_view(db, centre) -> dict:
        country, state = place_of(centre) or ("", "")
        teachers = db.query(Teacher).filter(
            Teacher.center_code == centre.center_code).order_by(Teacher.full_name, Teacher.id).all()
        modules = load_modules(db)
        courses = [{"id": m["id"], "title": m["title"]} for m in modules.values()
                   if m.get("course") and m["live"] and is_offered(m, country, state)]
        offered = {c["id"] for c in courses}
        taught = classes_of(db, centre.center_code)
        rows = standings(db, centre, teachers)
        for row in rows:
            found = {course_of(name, year, state) for name, year in taught.get(row["id"], [])}
            row["suggested"] = [c["id"] for c in courses if c["id"] in found & offered]
        return {
            "center_code": centre.center_code, "center_name": centre.center_name, "state": state,
            "has_safety": any(m.get("safety_for") == state and m["live"] for m in modules.values()),
            "courses": courses, "checks": CHECKS.get(state, OTHER_CHECKS), "teachers": rows,
        }

    @router.get("/centre")
    def read_centre(center_code: str, request: Request, db=Depends(session)):
        require_centre_admin(request, db, center_code)
        centre = db.query(Centre).filter(Centre.center_code == center_code).first()
        if not centre:
            raise HTTPException(status_code=404, detail="This centre does not exist.")
        return {"open": bool(opened(db)), **centre_view(db, centre)}

    @router.put("/teachers/{teacher_id}")
    def set_up_teacher(teacher_id: int, data: TeacherSetup, request: Request, db=Depends(session)):
        teacher = db.get(Teacher, teacher_id)
        admin = require_centre_admin(request, db, teacher.center_code if teacher else "")
        if not teacher:
            raise HTTPException(status_code=404, detail="This teacher does not exist.")
        centre = db.query(Centre).filter(Centre.center_code == teacher.center_code).first()
        view = centre_view(db, centre)
        if set(data.courses) - {c["id"] for c in view["courses"]}:
            raise HTTPException(status_code=400, detail="One of these courses is not offered at this centre.")
        number = (data.check_number or "").strip() or None
        check = (data.check_type if number or data.check_expiry else None, number, data.check_expiry)
        if any(check) and not all(check):
            raise HTTPException(status_code=400, detail="Fill in the check's type, number and expiry date, or leave all of them empty.")
        if check[0] and check[0] not in view["checks"]:
            raise HTTPException(status_code=400, detail="Please choose one of the listed checks.")
        row = setup_of(db, teacher_id)
        row.courses, row.relief_only = sorted(set(data.courses)), data.relief_only
        if data.early is not None:
            row.early = data.early
        if check != (row.check_type, row.check_number, row.check_expiry):
            row.check_type, row.check_number, row.check_expiry = check
            row.check_by, row.check_at = admin.username, datetime.utcnow()
        db.commit()
        return read_centre(teacher.center_code, request, db)

    # ---- Head office ----

    @router.get("/overview")
    def overview(admin=Depends(require_super_admin), db=Depends(session)):
        opened_at = opened(db)
        centres = db.query(Centre).order_by(Centre.center_name).all()
        return {
            # Head office is in the default time zone.
            "opened_at": local_date(opened_at, None) if opened_at else None, "days": DAYS_FOR_CURRENT_TEACHERS,
            "centres": [centre_view(db, centre) for centre in centres],
            "modules": [{key: m[key] for key in ("id", "title", "section", "live")}
                        for m in load_modules(db).values()],
        }

    @router.post("/open")
    def open_training(data: Open, admin=Depends(require_super_admin), db=Depends(session)):
        row = db.get(TrainingSettings, 1)
        if not row:
            row = TrainingSettings(id=1)
            db.add(row)
        if data.open != bool(row.opened_at):
            row.opened_at = datetime.utcnow() if data.open else None
            db.commit()
        return overview(admin, db)

    @router.get("/modules/{module_id}")
    def read_for_editing(module_id: str, admin=Depends(require_super_admin), db=Depends(session)):
        module = load_modules(db).get(module_id)
        if not module:
            raise HTTPException(status_code=404, detail="This module does not exist.")
        return module

    @router.put("/modules/{module_id}")
    def change_module(module_id: str, data: ModuleEdit, admin=Depends(require_super_admin), db=Depends(session)):
        module = read_for_editing(module_id, admin, db)
        if module["revision"] != data.revision:
            raise HTTPException(status_code=409, detail="Someone else has just changed this module. Open it again to see their version.")
        content = clean_module(data)
        row = db.get(TrainingModule, module_id)
        if not row:
            row = TrainingModule(module_id=module_id)
            db.add(row)
        row.content, row.live = content, data.live
        row.revision = module["revision"] + 1
        row.pass_from = row.revision if data.ask_again else module["pass_from"]
        row.changed_by, row.changed_at = admin.username, datetime.utcnow()
        db.commit()
        return read_for_editing(module_id, admin, db)

    return router
