"""
What the AI tutor is told when a student asks for an explanation in a review.

Plain Python with no database, so what is sent can be tested on its own. A
request holds the question as the review page has it: blocks, options and the
correct answer, whatever the question type, plus the passage for Reading.
"""

import re

from naplan_marking import as_list, is_blank, parse_saved_value, unwrap_correct_answer

EXAMS = {
    "selective": "the NSW Selective High School Placement Test",
    "oc": "the NSW Opportunity Class Placement Test",
    "naplan": "NAPLAN",
}

# Where the Mathematical Reasoning pages load option pictures from.
EXAM_IMAGES_URL = "https://storage.googleapis.com/exammoduleimages/"
IMAGE_FILE = re.compile(r"(?:^|[)\s])([^\s)]+\.(?:png|jpe?g|gif|webp))$", re.IGNORECASE)
MAX_PICTURES = 8


def plain(value):
    text = str(value if value is not None else "")
    for gap in ("[BLANK]", "{{dropdown}}"):
        text = text.replace(gap, "____")
    return " ".join(text.split())


def item_name(item):
    """The words on a card, or its id ("fan_1" as "fan 1") when it is a picture."""
    return plain(item.get("text") or str(item.get("id") or "").replace("_", " "))


def number_suffix(day):
    day = int(day)
    if 10 <= day % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


class QuestionText:
    """Writes a question out in words and collects its pictures in order."""

    def __init__(self, question):
        question = question or {}
        self.pictures = []
        self.type = question.get("question_type")
        self.blocks = [
            b for b in as_list(
                question.get("question_blocks") or question.get("blocks")
            ) if isinstance(b, dict)
        ]
        self.options = self._options(question.get("options"))
        self.correct = unwrap_correct_answer(question.get("correct_answer"))
        if is_blank(self.correct):
            self.correct = next(
                (b["correct_answers"] for b in self.blocks if b.get("correct_answers")), None)

        self.lines = []
        self._add(question.get("question_text"))
        for block in self.blocks:
            self._add_block(block)
        self.option_lines = [
            f"{key}: {self._option_text(value)}" for key, value in self.options.items()
        ]

    # ----------------------------------------------------- pictures

    def _picture(self, source):
        """A reference such as [Picture 2], or None when it is not a picture."""
        source = plain(source)
        name = IMAGE_FILE.search(source)
        if source.startswith("https://"):
            url = source
        elif name:
            url = EXAM_IMAGES_URL + name.group(1)
        else:
            return None
        if url not in self.pictures:
            if len(self.pictures) >= MAX_PICTURES:
                return "[a picture you cannot see]"
            self.pictures.append(url)
        return f"[Picture {self.pictures.index(url) + 1}]"

    def _option_text(self, value):
        if isinstance(value, dict):
            picture = self._picture(value.get("image") or value.get("src"))
            words = plain(value.get("text") or value.get("label") or value.get("content"))
            return " ".join(x for x in (words, picture) if x)
        return self._picture(value) or plain(value)

    # ----------------------------------------------------- question

    def _options(self, options):
        options = parse_saved_value(options)
        if not options:
            options = next((b["options"] for b in self.blocks
                            if b.get("type") == "single_gap" and b.get("options")), None)
        if isinstance(options, dict):
            return dict(options)
        if isinstance(options, list):
            # Written as "A) 5" in Mathematical Reasoning.
            result = {}
            for i, option in enumerate(options):
                key = chr(ord("A") + i)
                if isinstance(option, str):
                    option = re.sub(rf"^\s*{key}\)\s*", "", option)
                result[key] = option
            return result
        return {}

    def _add(self, text):
        """Adds a line, unless an earlier line already says it."""
        text = plain(text)
        if text and not any(text in line for line in self.lines):
            self.lines = [line for line in self.lines if line not in text]
            self.lines.append(text)

    def _add_block(self, block):
        kind = block.get("type")
        if kind == "reading":
            return

        for key in ("content", "text", "sentence"):
            if isinstance(block.get(key), str):
                self._add(block[key])

        if kind == "image":
            picture = self._picture(block.get("src") or block.get("name"))
            if picture and block.get("role") != "option":
                self.lines.append(picture)
            elif picture:
                letter = chr(ord("A") + sum(
                    1 for b in self.blocks[:self.blocks.index(block)]
                    if b.get("type") == "image" and b.get("role") == "option"))
                self.options.setdefault(letter, block.get("src") or block.get("name"))
        elif kind == "image-multi-select":
            for option in block.get("options") or []:
                self.options[option.get("id")] = option
        elif kind == "gap_fill" and block.get("word_bank"):
            self._add("Words to choose from: " + ", ".join(map(plain, block["word_bank"])))
        elif kind == "cloze-dropdown" and block.get("options"):
            self._add("Words to choose from: " + ", ".join(map(plain, block["options"])))
        elif kind == "true_false":
            for i, statement in enumerate(block.get("statements") or [], 1):
                self._add(f"Statement {i}: {plain(statement)}")
        elif kind == "matching":
            if block.get("left_items"):
                self._add("Match each of: " + self._names(block["left_items"]))
                self._add("with one of: " + self._names(block.get("right_items")))
            else:
                self._add("Make pairs from: " + self._names(block.get("items")))
        elif kind == "ordering":
            direction = plain(block.get("order_direction")).replace("_", " ").lower()
            self._add(f"Put in order{f' ({direction})' if direction else ''}: "
                      + self._names(block.get("items")))
        elif kind == "calendar":
            self._add(
                f"A calendar for {plain(block.get('month'))} {plain(block.get('year'))}. "
                f"The 1st is a {plain(block.get('start_day'))} and the month has "
                f"{plain(block.get('days_in_month'))} days.")

    def _names(self, items):
        names = []
        for item in items or []:
            picture = self._picture(item.get("image"))
            names.append(" ".join(x for x in (item_name(item), picture) if x))
        return ", ".join(names)

    # ----------------------------------------------------- answer

    def _item(self, item_id):
        for block in self.blocks:
            for key in ("items", "left_items", "right_items"):
                for item in block.get(key) or []:
                    if item.get("id") == item_id:
                        return item_name(item)
        return plain(str(item_id).replace("_", " "))

    def correct_answer(self):
        """The correct answer in words, for any question type."""
        values = as_list(self.correct)
        kinds = {b.get("type") for b in self.blocks}

        if values and all(isinstance(v, dict) for v in values):
            return "; ".join(
                f"{self._item(v.get('left'))} with {self._item(v.get('right'))}" for v in values)
        if "ordering" in kinds:
            return ", then ".join(self._item(v) for v in values)
        if "true_false" in kinds:
            return "; ".join(f"Statement {i} is {v}" for i, v in enumerate(values, 1))
        if "calendar" in kinds and values and str(values[0]).isdigit():
            month = next(b.get("month") for b in self.blocks if b.get("type") == "calendar")
            return f"the {values[0]}{number_suffix(values[0])} of {plain(month)}"
        if "gap_fill" in kinds and len(values) > 1:
            return "; ".join(f"Gap {i}: {plain(v)}" for i, v in enumerate(values, 1))
        return ", ".join(
            f"{v}: {self._option_text(self.options[v])}"
            if isinstance(v, str) and v in self.options else plain(v)
            for v in values)


def passage_text(passage):
    """The reading passage, in any of the shapes the exams store it in."""
    passage = parse_saved_value(passage)
    if isinstance(passage, str):
        return passage.strip()
    if isinstance(passage, list):
        return "\n\n".join(filter(None, map(passage_text, passage)))
    if not isinstance(passage, dict):
        return ""

    parts = [
        str(passage[key]).strip()
        for key in ("title", "content", "text")
        if isinstance(passage.get(key), str) and passage[key].strip()
    ]
    for key in ("paragraphs", "extracts"):
        value = passage.get(key)
        if isinstance(value, dict):
            label = "Extract" if key == "extracts" else "Paragraph"
            parts += [f"{label} {k}\n{passage_text(v)}" for k, v in value.items()]
        elif isinstance(value, list):
            for i, v in enumerate(value):
                # Named the way the answer options name them.
                name = v.get("extract_id") if isinstance(v, dict) else None
                heading = f"Extract {name or chr(ord('A') + i)}\n" if key == "extracts" else ""
                parts.append(heading + passage_text(v))
    return "\n\n".join(parts)


def build_messages(request, year=None, with_pictures=True):
    """The chat messages for one explanation request (a dict)."""
    question = QuestionText(request.get("question"))
    passage = passage_text(request.get("passage"))

    exam = EXAMS.get(str(request.get("program") or "").lower(), "school exams")
    subject = plain(request.get("subject"))
    about = f"{subject + ' questions in ' if subject else ''}{exam}"
    student = f"a {plain(year)} student" if year else "a primary school student"

    sections = [
        f"You are an expert tutor for {about}. Explain this question to {student}, "
        "so that they understand how to reach the answer and not only what it is."
    ]
    if passage:
        sections.append(f"Passage:\n{passage}")
    sections.append("Question:\n" + ("\n".join(question.lines) or "(not available)"))
    if question.option_lines:
        sections.append("Options:\n" + "\n".join(question.option_lines))
    sections.append(f"Correct answer: {question.correct_answer() or '(not available)'}")

    if question.pictures:
        sections.append(
            "The pictures are attached in the order of their numbers. Look at them "
            "carefully before you explain."
            if with_pictures else
            "You cannot see the pictures. Do not guess what they show. Explain how to "
            "work out the answer and what to look for in them.")

    headings = ["What this question is testing"]
    if passage:
        headings.append("Where to look in the passage")
    headings.append("Why the answer is right")
    headings.append("Why the other options are incorrect" if question.option_lines
                    else "A mistake to avoid")
    sections.append(
        "The correct answer above is final. Use simple language, about 100 to 130 words "
        "in total, with these headings in **bold**:\n"
        + "\n".join(f"**{h}**" for h in headings))

    prompt = "\n\n".join(sections)
    if not (question.pictures and with_pictures):
        return [{"role": "user", "content": prompt}], False

    content = [{"type": "text", "text": prompt}]
    for url in question.pictures:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "user", "content": content}], True


def explain(client, request, year=None):
    """Ask the AI. If it can't open a picture, ask again without the pictures."""
    def ask(messages):
        reply = client.chat.completions.create(
            model="gpt-4.1-mini", messages=messages, temperature=0.2)
        text = (reply.choices[0].message.content or "").strip()
        if not text:
            raise ValueError("The AI sent an empty explanation")
        return text

    messages, has_pictures = build_messages(request, year)
    try:
        return ask(messages)
    except Exception:
        if not has_pictures:
            raise
        return ask(build_messages(request, year, with_pictures=False)[0])
