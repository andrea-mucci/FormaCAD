"""Collect explicitly missing advanced measurements, then rerun the complete reader."""

from . import advanced14, chat11, dialog10, draft13
from .hybrid_native import require


def rebuild(prompt, answers=()):
    require(
        advanced14.eligible(prompt) and "?" in prompt,
        "Use a comma-separated advanced plate description with ? for each missing number.",
    )
    require(
        isinstance(answers, (list, tuple)) and len(answers) <= prompt.count("?") <= 64,
        "Invalid answer count.",
    )
    text = prompt
    for answer in answers:
        require(isinstance(answer, str) and len(answer) <= 40, "Give one short measurement.")
        value = dialog10.clean(answer)
        require(
            dialog10.LENGTH.fullmatch(value), "Give a single number, optionally with a length unit."
        )
        text = text.replace("?", value, 1)
    return text


def question(text):
    _, *lines = draft13.clauses(text)
    for n, line in enumerate(lines, 1):
        for phrase in line.split(","):
            if "?" in phrase:
                require(phrase.count("?") == 1, "Use one measurement per phrase.")
                return f"Operation {n} · {line}. What number replaces ? in ‘{phrase.strip()}’?"
    raise ValueError("No missing measurement.")


def collect(parser, prompt, root, read=input, write=print, answers=()):
    answers = list(answers)
    rebuild(prompt, answers)
    root.mkdir(parents=True, exist_ok=False)
    turn = 0
    while True:
        text = rebuild(prompt, answers)
        path = root / f"advanced-{turn:03}.json"
        trace = dict(prompt=prompt, answers=answers.copy())
        chat11.write_json(path, dict(advanced=trace))
        write(f"Resume with --draft {path} and a fresh output directory.")
        if "?" not in text:
            try:
                require(
                    advanced14.eligible(text),
                    "The answers must preserve the advanced operation description.",
                )
                proposal = parser.inspect(text)
                require(proposal["route"] == "advanced14", "Expected an advanced reading.")
            except ValueError as exc:
                write(str(exc))
                write(
                    "Use undo to revise the last answer, or /quit and revise the original request."
                )
            else:
                for a in [proposal, *proposal["candidates"]]:
                    a["trace"]["clarification"] = trace
                return proposal
        else:
            write(question(text))
        while True:
            value = read("Measurement, undo or /quit > ").strip()
            if value == "/quit":
                return None
            try:
                if value.lower() == "undo":
                    require(answers, "There is no answer to undo.")
                    answers.pop()
                else:
                    require("?" in text, "Use undo before replacing an answer.")
                    rebuild(prompt, [*answers, value])
                    answers.append(value)
                turn += 1
                break
            except ValueError as exc:
                write(str(exc))
