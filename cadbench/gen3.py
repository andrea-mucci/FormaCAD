"""Learn operation boundaries and dimension programs, retaining inspectable fallback decisions."""

import re
from . import constraints2, gen, gen2, gen_model, links3, wording2
from .hybrid_native import require

NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
PAIR = re.compile(rf"(?<!\w)\(\s*({NUM})\s*,\s*({NUM})\s*\)\s*(mm|cm|in)\b", re.I)
UNSUPPORTED = re.compile(
    r"\b(?:unless|neither|either|never|except|without|not|fillets?|chamfers?|threads?|threaded|splines?|lofts?|sweeps?)\b|n['’]t\b",
    re.I,
)


HEADER = re.compile(
    r"^(?:all (?:lengths|dimensions) (?:are )?in|units?\s*[:=])\s*(mm|cm|in)\s*[.,:;]\s*", re.I
)
LABEL = re.compile(
    rf"\b(width|depth|thickness|height|diameter|length|recess|bore|side|x|y)\s*[:=]?\s+({NUM})(?!\w|\.\d|\s*(?:mm\b|cm\b|in\b|deg|°))",
    re.I,
)


def normalize(body):
    body = wording2.normalize(body).strip()
    header = HEADER.match(body)
    if header:
        # Only fill explicitly labelled lengths. Leave counts and angles untouched.
        unit = header[1].lower()
        body = LABEL.sub(lambda m: f"{m[1]} {m[2]} {unit}", body[header.end() :])
    body = PAIR.sub(r"X \1 \3, Y \2 \3", body)
    body = re.sub(
        r"\b(?:and )?then\s+(?=add|make|cut|drill|place|put|create|raise)",
        "then ",
        body,
        flags=re.I,
    )
    return body


def summary(a):
    return {
        k: a[k]
        for k in ("request", "bindings", "route", "program", "generated", "segments", "alternative")
        if k in a
    }


class Learned(gen2.Parser):
    def __init__(self, operations, strict):
        from . import segment3, formula3

        super().__init__(operations, strict)
        self.segment = segment3.load()
        self.formulas = formula3.load()
        self.sharing = gen_model.load(links3.WEIGHTS)

    def translators(self):
        return [("links3", self.sharing), *super().translators()]

    def linear(self, text, proposal):
        from . import formula3

        if not formula3.candidate(text) and len(constraints2.REF.findall(text.lower())) < 3:
            return None
        try:
            link = self.formulas.translate(text)
            constraints2.apply(proposal, link)
            return link
        except ValueError as exc:
            if self.strict:
                raise
            link = super().linear(text, proposal)
            if link is None:
                raise exc
            link["neural_error"] = str(exc)
            proposal["questions"].append(
                "The neural formula was rejected. Check the grammar interpretation of " + text
            )
            return link

    def inspect(self, prompt):
        body, commands = gen.split(prompt)
        normalized = normalize(body)
        segments = self.segment.split(normalized)
        require(
            2 <= len(segments) <= 17 and all(s.strip() for s in segments),
            "Check the predicted operation boundaries.",
        )
        joined = ". ".join(segments)
        require(
            re.findall(NUM, normalized) == re.findall(NUM, joined),
            "Operation segmentation changed a number.",
        )
        operations, extra, selectors, relative = self.previous.prepare(joined)
        require(not extra, "Keep relationship instructions after the operations.")
        a = self.prepared(prompt, operations, commands, selectors, relative)
        a.update(pipeline="segmented", segments=segments)
        a["questions"].append(
            "Check the predicted operation boundaries, measurements and their order."
        )
        return a


class Parser:
    def __init__(self, learned, previous):
        self.learned = learned
        self.previous = previous

    def inspect(self, prompt):
        body, commands = gen.split(prompt)
        require(
            not any(UNSUPPORTED.search(x) for x in commands),
            "Clarify unsupported or negated dimensions.",
        )
        require(
            not UNSUPPORTED.search(body),
            "Clarify unsupported or negated operations before proposing a part.",
        )
        if self.previous is None:
            return self.learned.inspect(prompt) | dict(mode="gen3-strict")
        proposals = {}
        comparison = {}
        for name, model in [("segmented", self.learned), ("gen2", self.previous)]:
            try:
                proposals[name] = model.inspect(prompt)
            except ValueError as exc:
                comparison[name + "_error"] = str(exc)
        require(proposals, " ".join(dict.fromkeys(comparison.values())))
        a = proposals.get("segmented") or proposals["gen2"]
        if len(proposals) == 2:
            disagreement = gen2.signature(a) != gen2.signature(proposals["gen2"])
            comparison["agreement"] = not disagreement
            if disagreement:
                comparison["segmented_alternative"] = summary(a)
                a = proposals["gen2"]
                a["questions"].append(
                    "The two pipelines disagree. Gen-2 is selected. Compare the alternative before export."
                )
        else:
            a["warnings"].append("Only one pipeline succeeded. Review the rejected interpretation.")
        return a | dict(mode="gen3", pipeline=a.get("pipeline", "gen2"), comparison=comparison)


def load(*, strict=False):
    from . import ops2

    ops = ops2.load()
    return Parser(Learned(ops, strict), None if strict else gen2.Parser(ops, False))
