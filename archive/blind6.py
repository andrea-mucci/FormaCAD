"""Independent wording comparison against canonical editable Gen-4 requests."""

from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import torch

from . import blind5, blind6_cases, gen4, gen5, gen6
from .hybrid_native import require

DIGEST = "ebfd5a23b2ca55c96d8bc5fa232165196a94faf42c746d9f8e3a7d1f150c52fd"


def inputs():
    require(
        sha256(Path(blind6_cases.__file__).read_bytes()).hexdigest() == DIGEST,
        "Changed frozen wording",
    )
    return list(blind6_cases.cases())


def evaluate(model, case, refs):
    try:
        a = model.inspect(case["prompt"])
    except ValueError as exc:
        a = dict(error=str(exc))
    result = blind5.score(case["task"], refs, a)
    if "error" not in a:
        result.update(route=a["route"])
        if case["task"] == "ask" and result["ok"]:
            labels = [o.get("label") for o in result["question"]["options"]]
            result["ok"] = bool(all(labels) and len(set(labels)) == len(refs))
    return result


def run():
    torch.set_num_threads(1)
    old = gen4.load()
    models = dict(gen5=gen5.load(), strict=gen6.load(strict=True), gen6=gen6.load())

    @cache
    def reference(text):
        a = old.inspect(text)
        require(not a.get("clarification"), "Ambiguous reference")
        return a["request"]

    rows = []
    for case in inputs():
        refs = list(map(reference, case["canonical"]))
        require(len(refs) < 2 or refs[0] != refs[1], "Duplicate choice")
        rows.append(
            case | dict(references=refs) | {k: evaluate(m, case, refs) for k, m in models.items()}
        )
    counts = Counter(r["task"] for r in rows)
    totals = dict(n=counts)
    for m in models:
        totals[m] = {k: sum(r[m]["ok"] for r in rows if r["task"] == k) for k in counts}
    return dict(input_sha256=DIGEST, totals=totals, cases=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
