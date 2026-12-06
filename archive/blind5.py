"""Compare exact editable requests against Gen-4 canonical wording."""

from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import blind5_cases, gen4, gen5
from .hybrid_native import require

DIGEST = "24a06bad58975562b082c378a01384afd32e5933e570de303fe02742c6e47f8d"


def score(task, refs, a):
    if "error" in a:
        return dict(ok=task == "reject", error=a["error"])
    question = a.get("clarification")
    alternatives = [c["request"] for c in a["candidates"]]
    if task == "ask":
        listed = {o["id"] for o in question["options"]} if question else set()
        visible = [c["request"] for c in a["candidates"] if c["id"] in listed]
        ok = bool(
            question
            and question.get("required")
            and len(visible) == len(refs)
            and all(r in visible for r in refs)
        )
    else:
        ok = task == "explicit" and not question and a["request"] == refs[0]
    return dict(ok=ok, question=question, selected=a["request"], alternatives=alternatives)


def run():
    require(
        sha256(Path(blind5_cases.__file__).read_bytes()).hexdigest() == DIGEST,
        "Stress cases changed",
    )
    torch.set_num_threads(1)
    models = {"gen4": gen4.load(), "gen5": gen5.load()}

    @cache
    def reference(prompt):
        a = models["gen4"].inspect(prompt)
        require(not a.get("clarification"), "Ambiguous reference")
        return a["request"]

    results = []
    for case in blind5_cases.cases():
        refs = list(map(reference, case["canonical"]))
        if len(refs) > 1:
            require(refs[0] != refs[1], "Duplicate reference")
        row = case | dict(references=refs)
        for name, model in models.items():
            try:
                a = model.inspect(case["prompt"])
            except ValueError as exc:
                a = dict(error=str(exc))
            row[name] = score(case["task"], refs, a)
        results.append(row)
    return dict(
        input_sha256=DIGEST,
        totals=dict(
            n=Counter(r["task"] for r in results),
            **{m: Counter(r["task"] for r in results if r[m]["ok"]) for m in models},
        ),
        cases=results,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
