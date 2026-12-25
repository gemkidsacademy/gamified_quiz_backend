"""
Whose details a login may open.

auth.py checks that a request carries a valid login. This checks that the
login may have what the request asks for:

* Students, parents and guests may only use the endpoints in FAMILY_ENDPOINTS,
  and only for themselves, their own children and their own centre. A student
  marked inactive has nothing to open, even with a login from before.
* Admins and teachers may only use their own centre and its students.
* Super admins may use everything.

An endpoint that is not listed here is for staff only. So a new endpoint that a
student's or parent's page calls must be added to FAMILY_ENDPOINTS.

It follows AUTH_MODE (see auth.py): ``log`` lets every request through and
counts the ones that would be refused, by endpoint, at ``GET /auth/audit``;
``enforce`` answers them with 403.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Optional

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func

from auth import auth_mode, is_public, record_not_allowed, request_claims

STUDENT, PARENT, GUEST = "student", "parent", "guest"

_STUDENT_ENDPOINTS = """
    POST /api/ai/explain-question
    POST /api/ai/explain-question-selective-reading
    POST /api/exams/foundational/next-section
    GET /api/exams/naplan-writing/current
    GET /api/exams/oc-reading-attempts
    GET /api/exams/oc-reading-homework-attempts
    GET /api/exams/oc-reading-homework-report
    GET /api/exams/oc-reading-report
    GET /api/exams/oc-writing/current
    GET /api/exams/oc-writing/result
    GET /api/exams/reading-content/{exam_id}
    GET /api/exams/reading-content-homework/{exam_id}
    GET /api/exams/reading-report
    GET /api/exams/review-oc-reading
    GET /api/exams/review-oc-reading-homework
    GET /api/exams/review-reading
    POST /api/exams/start-oc-reading
    POST /api/exams/start-oc-reading-homework
    POST /api/exams/start-reading
    POST /api/exams/submit-oc-reading
    POST /api/exams/submit-oc-reading-homework
    POST /api/exams/submit-reading
    GET /api/exams/writing/current
    GET /api/exams/writing/history-by-attempt
    GET /api/exams/writing/result
    GET /api/exams/writing/result-by-attempt
    GET /api/exams/writing/review-by-attempt
    POST /api/exams/writing/submit
    GET /api/student/available-subjects
    GET /api/student/available-subjects-naplan
    GET /api/student/exam-access
    GET /api/student/exam-attempts/oc-mathematical-reasoning
    GET /api/student/exam-attempts/oc-thinking-skills
    GET /api/student/exam-attempts/thinking-skills
    GET /api/student/exam-dates/mathematical-reasoning
    GET /api/student/exam-dates/naplan-language-conventions
    GET /api/student/exam-dates/naplan-language-conventions-homework
    GET /api/student/exam-dates/naplan-numeracy
    GET /api/student/exam-dates/naplan-numeracy-homework
    GET /api/student/exam-dates/naplan-reading
    GET /api/student/exam-dates/naplan-reading-homework
    GET /api/student/exam-dates/reading
    GET /api/student/exam-report/foundational-skills
    GET /api/student/exam-report/mathematical-reasoning
    GET /api/student/exam-report/naplan-language-conventions
    GET /api/student/exam-report/naplan-language-conventions-homework
    GET /api/student/exam-report/naplan-numeracy
    GET /api/student/exam-report/naplan-numeracy-homework
    GET /api/student/exam-report/naplan-reading
    GET /api/student/exam-report/naplan-reading-homework
    GET /api/student/exam-report/oc-mathematical-reasoning
    GET /api/student/exam-report/oc-thinking-skills
    GET /api/student/exam-report/reading
    GET /api/student/exam-report/thinking-skills
    GET /api/student/exam-review/mathematical-reasoning
    GET /api/student/exam-review/naplan-language-conventions
    GET /api/student/exam-review/naplan-language-conventions-homework
    GET /api/student/exam-review/naplan-numeracy
    GET /api/student/exam-review/naplan-numeracy-homework
    GET /api/student/exam-review/naplan-reading
    GET /api/student/exam-review/naplan-reading-homework
    GET /api/student/exam-review/oc-mathematical-reasoning
    GET /api/student/exam-review/oc-thinking-skills
    GET /api/student/exam-review/reading
    GET /api/student/exam-review/thinking-skills
    POST /api/student/finish-exam
    POST /api/student/finish-exam-oc-mathematical-reasoning
    POST /api/student/finish-exam/foundational-skills
    POST /api/student/finish-exam/naplan-language-conventions
    POST /api/student/finish-exam/naplan-numeracy
    POST /api/student/finish-exam/naplan-reading
    POST /api/student/finish-exam/oc-thinking-skills
    POST /api/student/finish-exam/thinking-skills
    POST /api/student/finish-homework-exam/naplan-language-conventions
    POST /api/student/finish-homework-exam/naplan-numeracy
    POST /api/student/finish-homework-exam/naplan-reading
    POST /api/student/finish-homework-math-reasoning
    POST /api/student/finish-homework-oc-mathematical-reasoning
    POST /api/student/finish-homework-thinkingskills
    GET /api/student/homework-attempts/oc-mathematical-reasoning
    GET /api/student/homework-attempts/oc-thinking-skills
    GET /api/student/homework-attempts/thinking-skills
    GET /api/student/homework-dates/mathematical-reasoning
    GET /api/student/homework-dates/reading
    GET /api/student/homework-reading-content/{exam_id}
    GET /api/student/homework-report-by-session
    GET /api/student/homework-report/mathematical-reasoning
    GET /api/student/homework-report/oc-mathematical-reasoning
    GET /api/student/homework-report/oc-thinking-skills
    GET /api/student/homework-report/reading
    GET /api/student/homework-report/thinking-skills
    GET /api/student/homework-review-by-session/reading
    GET /api/student/homework-review/mathematical-reasoning
    GET /api/student/homework-review/oc-mathematical-reasoning
    GET /api/student/homework-review/oc-thinking-skills
    GET /api/student/homework-review/reading
    GET /api/student/homework-review/thinking-skills
    GET /api/student/homework-writing-content/{homework_id}
    GET /api/student/homework-writing-history-by-attempt
    GET /api/student/homework-writing-report
    GET /api/student/homework-writing-result-by-attempt
    GET /api/student/homework-writing-review-by-attempt
    GET /api/student/oc-available-subjects
    GET /api/student/profile
    POST /api/student/start-exam
    POST /api/student/start-exam-oc-mathematical-reasoning
    POST /api/student/start-exam-oc-thinking-skills
    POST /api/student/start-exam-thinkingskills
    POST /api/student/start-exam/foundational-skills
    POST /api/student/start-exam/naplan-language-conventions
    POST /api/student/start-exam/naplan-numeracy
    POST /api/student/start-exam/naplan-reading
    POST /api/student/start-homework-exam/naplan-numeracy
    POST /api/student/start-homework-exam/naplan-reading
    POST /api/student/start-homework-mr
    POST /api/student/start-homework-oc-mathematical-reasoning
    POST /api/student/start-homework-oc-thinking-skills
    POST /api/student/start-homework-reading
    POST /api/student/start-homework-thinkingskills
    POST /api/student/start-homework-writing
    POST /api/student/start-homework/naplan-language-conventions
    POST /api/student/start-naplan-writing-exam
    POST /api/student/start-oc-writing-exam
    POST /api/student/start-writing-exam
    POST /api/student/submit-homework-oc-thinking-skills
    POST /api/student/submit-homework-reading
    POST /api/student/submit-homework-writing
    POST /student/current-gamified-quiz
    POST /student/gamified-welcome-quote
    POST /student/submit-quiz-answer
"""

_PARENT_ENDPOINTS = """
    POST /chatbot/parent-context
    POST /homework-support/parent/dashboard
    POST /homework-support/parent/invitation
    POST /homework-support/parent/response
    POST /homework-support/parent/time-slots
    GET /notifications
    POST /parent/current-gamified-quiz
    POST /parent/dashboard-access
    POST /parent/gamified-welcome-quote
    POST /parent/submit-quiz-answer
    GET /parent-teacher-interview/bookings
    POST /parent-teacher-interview/bookings
    PUT /parent-teacher-interview/bookings/{booking_id}
    GET /parent-teacher-interview/events
    GET /parent-teacher-interview/my-event
    GET /parent-teacher-interview/slots
    POST /welcome-quote
"""

_GUEST_ENDPOINTS = """
    POST /guest/current-gamified-quiz
    POST /guest/gamified-welcome-quote
    POST /guest/submit-quiz-answer
"""


def _lines(text: str) -> set:
    return {line.strip() for line in text.splitlines() if line.strip()}


FAMILY_ENDPOINTS = {
    STUDENT: _lines(_STUDENT_ENDPOINTS),
    PARENT: _lines(_PARENT_ENDPOINTS),
    GUEST: _lines(_GUEST_ENDPOINTS),
}

# Lists that cover every centre at once, or the accounts of the old website.
SUPER_ADMIN_ENDPOINTS = {
    "GET /api/students/basic",
    "GET /user_ids",
    "GET /users/info/{user_id}",
    "PUT /edit-user/{user_id}",
}

# Endpoints that name an exam sitting or a booking instead of a student:
# (parameter, model, the model's column that the parameter holds).
STUDENT_BEHIND = {
    "GET /api/exams/oc-reading-homework-report": ("session_id", "StudentHomeworkReadingOC", "id"),
    "GET /api/exams/oc-reading-report": ("session_id", "StudentExamReadingOC", "id"),
    "GET /api/exams/reading-report": ("session_id", "StudentExamReading", "id"),
    "GET /api/exams/review-oc-reading": ("session_id", "StudentExamReadingOC", "id"),
    "GET /api/exams/review-oc-reading-homework": ("session_id", "StudentHomeworkReadingOC", "id"),
    "GET /api/exams/review-reading": ("session_id", "StudentExamReading", "id"),
    "POST /api/exams/submit-oc-reading": ("session_id", "StudentExamReadingOC", "id"),
    "POST /api/exams/submit-oc-reading-homework": ("session_id", "StudentHomeworkReadingOC", "id"),
    "POST /api/exams/submit-reading": ("session_id", "StudentExamReading", "id"),
    "POST /api/student/submit-homework-reading": ("session_id", "StudentHomeworkReading", "id"),
    "GET /api/student/homework-report-by-session": ("session_id", "StudentHomeworkReading", "id"),
    "GET /api/student/homework-review-by-session/reading": ("session_id", "StudentHomeworkReading", "id"),
    "GET /api/exams/writing/history-by-attempt": ("attempt_id", "StudentWritingSnapshot", "exam_attempt_id"),
    "GET /api/exams/writing/result-by-attempt": ("attempt_id", "StudentWritingSnapshot", "exam_attempt_id"),
    "GET /api/exams/writing/review-by-attempt": ("attempt_id", "StudentExamWriting", "id"),
    "GET /api/student/writing/review/{attempt_id}": ("attempt_id", "StudentWritingSnapshot", "exam_attempt_id"),
    "GET /api/student/homework-writing-history-by-attempt": (
        "attempt_id", "StudentHomeworkWritingSnapshot", "exam_attempt_id"),
    "GET /api/student/homework-writing-result-by-attempt": (
        "attempt_id", "StudentHomeworkWritingSnapshot", "exam_attempt_id"),
    "GET /api/student/homework-writing-review-by-attempt": ("attempt_id", "StudentHomeworkWriting", "id"),
    "GET /api/student/homework-writing/review/{attempt_id}": (
        "attempt_id", "StudentHomeworkWritingSnapshot", "exam_attempt_id"),
    "POST /api/student/finish-homework-thinkingskills": (
        "exam_attempt_id", "StudentHomeworkThinkingSkills", "id"),
    "PUT /parent-teacher-interview/bookings/{booking_id}": (
        "booking_id", "ParentTeacherInterviewBooking", "id"),
    "DELETE /delete_student_exam_module/{id}": ("id", "Student", "id"),
}

# Endpoints that name something of a centre by its number: the same, for models
# with a center_code.
CENTRE_BEHIND = {
    "GET /admin/academic-terms/{target_term_id}/copy-source-options": ("target_term_id", "AcademicTerm", "id"),
    "POST /admin/academic-terms/{target_term_id}/copy-classes": ("target_term_id", "AcademicTerm", "id"),
    "PUT /academic-term-gamified/{term_id}/set-current": ("term_id", "AcademicTerm", "id"),
    "PUT /academic-term-gamified/{term_id}": ("term_id", "AcademicTerm", "id"),
    "DELETE /academic-term-gamified/{term_id}": ("term_id", "AcademicTerm", "id"),
    "PUT /activity-types/{activity_id}/status": ("activity_id", "ActivityType", "id"),
    "PUT /activity-types/{activity_id}": ("activity_id", "ActivityType", "id"),
    "DELETE /activity-types/{activity_id}": ("activity_id", "ActivityType", "id"),
    "PUT /class-configuration/{class_id}": ("class_id", "ClassConfiguration", "id"),
    "DELETE /class-configuration/{class_id}": ("class_id", "ClassConfiguration", "id"),
    "PUT /classes/{class_id}": ("class_id", "Class", "id"),
    "PUT /admin/update-class/{class_id}": ("class_id", "Class", "id"),
    "DELETE /admin/delete-class/{class_id}": ("class_id", "Class", "id"),
    "PUT /update-class-years-exam-module/{id}": ("id", "ClassYearExamModule", "id"),
    "DELETE /delete-class-years-exam-module/{id}": ("id", "ClassYearExamModule", "id"),
    "PUT /notifications/{notification_id}": ("notification_id", "GemAINotification", "id"),
    "PATCH /notifications/{notification_id}/active": ("notification_id", "GemAINotification", "id"),
}

STUDENT_KEYS = {"student_id", "student_ids", "studentId"}
EMAIL_KEYS = {"parent_email", "email"}
CENTRE_KEYS = {"center_code", "centre_code"}
CONTACT_KEYS = {"contact"}


class NotAllowed(Exception):
    """The reason is counted, so it must not hold anyone's details."""


def _tidy(value: Any) -> str:
    return str(value).strip().lower()


def _named(fields: Iterable, keys: set) -> set:
    """The values that a request gives for any of these names."""
    return {
        _tidy(value) for name, value in fields
        if name in keys and value is not None and _tidy(value)
    }


def _json_fields(value: Any) -> Iterable:
    """Every name and value in a JSON body, however deep."""
    if isinstance(value, dict):
        for name, inner in value.items():
            if isinstance(inner, (dict, list)):
                yield from _json_fields(inner)
                if isinstance(inner, list):
                    yield from ((name, i) for i in inner if not isinstance(i, (dict, list)))
            else:
                yield name, inner
    elif isinstance(value, list):
        for inner in value:
            yield from _json_fields(inner)


async def _request_fields(request: Request) -> list:
    """What the request asks for, as (name, value) pairs. Starlette keeps the
    body it has read, so the endpoint can still read it."""
    fields = list(request.path_params.items()) + list(request.query_params.multi_items())
    if request.method in ("GET", "HEAD"):
        return fields
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        form = await request.form()
        return fields + [(k, v) for k, v in form.multi_items() if isinstance(v, str)]
    body = await request.body()
    if body:
        try:
            fields += _json_fields(json.loads(body))
        except (ValueError, RecursionError):
            pass  # not JSON, so there is nothing here for the endpoint either
    return fields


def create_access_check(open_session: Callable, models: dict):
    """A dependency for the whole app. `models` holds main.py's names: the
    models are looked up on each request because they are defined later."""

    def find_student(db, value) -> Optional[Any]:
        """By the id that families know, or else by the row's own id: exam
        sittings hold either."""
        Student = models["Student"]
        return (
            db.query(Student).filter(func.lower(Student.student_id) == _tidy(value)).first()
            or db.query(Student).filter(func.lower(Student.id) == _tidy(value)).first()
        )

    def behind(db, table: dict, endpoint: str, fields: list, column: str) -> list:
        """The student or centre that a numbered record belongs to."""
        if endpoint not in table:
            return []
        name, model_name, key = table[endpoint]
        model = models[model_name]
        owners = []
        for value in _named(fields, {name}):
            if value.isdigit() or model_name == "Student":
                key_column = getattr(model, key)
                wanted = value if model_name == "Student" else int(value)
                owners += [row[0] for row in
                           db.query(getattr(model, column)).filter(key_column == wanted).limit(1)]
        return [owner for owner in owners if owner is not None]

    def check_family(db, kind: str, claims: dict, endpoint: str, fields: list) -> None:
        if endpoint not in FAMILY_ENDPOINTS[kind]:
            raise NotAllowed("staff only")
        me = _tidy(claims["sub"])
        if kind == GUEST:
            if _named(fields, CONTACT_KEYS) - {me}:
                raise NotAllowed("another person")
            return

        Student = models["Student"]
        mine = Student.parent_email if kind == PARENT else Student.student_id
        children = db.query(Student).filter(func.lower(mine) == me, Student.is_active.is_(True)).all()
        if not children:
            raise NotAllowed("no active student")

        asked_for = list(_named(fields, STUDENT_KEYS))
        asked_for += behind(db, STUDENT_BEHIND, endpoint, fields, "student_id")
        for value in asked_for:
            student = find_student(db, value)
            if student is None or student.id not in {child.id for child in children}:
                raise NotAllowed("another student")
        # A student's own sub is not an email, so this leaves only the family's.
        if _named(fields, EMAIL_KEYS) - {me} - {_tidy(child.parent_email) for child in children}:
            raise NotAllowed("another family")
        if _named(fields, CENTRE_KEYS) - {_tidy(child.center_code) for child in children}:
            raise NotAllowed("another centre")

    def check_staff(db, claims: dict, endpoint: str, fields: list) -> None:
        if endpoint in SUPER_ADMIN_ENDPOINTS:
            raise NotAllowed("super admin only")
        centres = _named(fields, CENTRE_KEYS)
        centres.update(map(_tidy, behind(db, CENTRE_BEHIND, endpoint, fields, "center_code")))
        asked_for = list(_named(fields, STUDENT_KEYS))
        asked_for += behind(db, STUDENT_BEHIND, endpoint, fields, "student_id")
        for value in asked_for:
            student = find_student(db, value)
            # A new student has no record yet.
            if student is not None:
                centres.add(_tidy(student.center_code))
        if centres - {_tidy(claims.get("center_code") or "")}:
            raise NotAllowed("another centre")

    def check(claims: dict, endpoint: str, fields: list) -> None:
        kind = claims.get("kind")
        if kind == "admin" and claims.get("role") == "SUPER_ADMIN":
            return
        db = open_session()
        try:
            if kind in FAMILY_ENDPOINTS:
                check_family(db, kind, claims, endpoint, fields)
            elif kind in ("admin", "teacher"):
                check_staff(db, claims, endpoint, fields)
            else:
                raise NotAllowed("unknown login")
        finally:
            db.close()

    async def access_check(request: Request) -> None:
        mode = auth_mode()
        if mode == "off" or is_public(request.url.path):
            return
        claims = request_claims(request)
        if claims is None:
            return  # AuthMiddleware has refused or counted it already
        endpoint = f"{request.method} {request.scope['route'].path}"
        try:
            fields = await _request_fields(request)
            await run_in_threadpool(check, claims, endpoint, fields)
        except NotAllowed as reason:
            record_not_allowed(endpoint, claims.get("kind"), str(reason))
            if mode == "enforce":
                raise HTTPException(status_code=403, detail="Your login can't open this")
        except Exception as error:
            if mode == "enforce":
                raise
            # While only counting, a fault here must not stop anyone.
            print(f"ACCESS CHECK: could not check {endpoint}: {type(error).__name__}")

    return access_check
