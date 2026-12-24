"""A stand-in for the OpenAI client that writes and checks quizzes."""
import json
import re
from types import SimpleNamespace
from unittest import mock


def question(prompt, answer, *wrong, right=None):
    """A question as the AI writes it. `right` is what a checker finds instead."""
    return SimpleNamespace(
        raw={
            "prompt": prompt, "correct_answer": answer,
            "wrong_answers": list(wrong),
        },
        right=[answer] if right is None else right,
    )


def sums(count, start=0):
    return [
        question(f"What is {n} + 100?", str(n + 100), str(n + 99), str(n + 101), str(n))
        for n in range(start, start + count)
    ]


class FakeAI:
    """Hands out one batch of questions per writing request."""

    def __init__(self, *batches, problems=None, broken_models=(), bad_notes=None):
        self.batches = list(batches)
        self.problems = problems or {}
        self.broken_models = broken_models
        self.bad_notes = bad_notes or {}  # question number: problem found
        self.requests = []
        create = mock.Mock(side_effect=self.reply)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    def reply(self, **request):
        self.requests.append(request)
        if request["model"] in self.broken_models:
            raise RuntimeError("model is gone")
        schema = request["response_format"]["json_schema"]["schema"]
        if "quiz_title" in schema["properties"]:
            batch = self.batches.pop(0) if len(self.batches) > 1 else self.batches[0]
            body = {
                "quiz_title": "Title", "instructions": "Do it",
                "questions": [q.raw for q in batch],
            }
            self.known = {q.raw["prompt"]: q.right for q in batch}
        elif "explanations" in schema["properties"]:
            text = request["messages"][-1]["content"]
            numbers = [int(n) for n in re.findall(r"^Question (\d+): ", text, re.M)]
            fields = schema["properties"]["explanations"]["items"]["properties"]
            body = {"explanations": [
                {"number": n, "problem": self.bad_notes.get(n, "none")} if "problem" in fields
                else {"number": n, "explanation": f"Because of rule {n}."} for n in numbers
            ]}
        else:
            body = {"questions": self.check(request["messages"][-1]["content"])}
        message = SimpleNamespace(content=json.dumps(body))
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    def check(self, text):
        checked = []
        for block in re.split(r"\n\n(?=Question \d+: )", text)[1:]:
            number, prompt = re.match(r"Question (\d+): (.*)", block).groups()
            options = dict(re.findall(r"^([A-D])\) (.*)$", block, re.M))
            source = next(p for p in self.known if p in prompt)
            right = [r.lower() for r in self.known[source]]
            checked.append({
                "number": int(number),
                "correct_options": [k for k, v in options.items() if v.lower() in right],
                "problem": self.problems.get(source, "none"),
            })
        return checked
