"""Suppress redundant questions only with explicit, feature-local evidence.

Keep all programs and never change their rank. No target, suite ID, parser vote or
geometry score establishes what a designer meant by a direction.
"""

import re

from .gen import SENTENCE

# Mirror values name the coordinate that changes sign, not the axis of reflection.
REFLECT = r"(?:mirror(?:ed|ing)?|reflect(?:ed|ing|ion)?|symmetric)"
MIRROR = {
    "both": rf"{REFLECT} (?:(?:across|on|about|in) )?(?:the )?(?:both (?:axes|centerlines)|horizontal and vertical centerlines|left to right and top to bottom)|four mirrored holes|mirror symmetric positions about both centerlines",
    "x": rf"{REFLECT} (?:the hole )?(?:across|about) (?:the )?y axis|reversing x only|{REFLECT} (?:bosses )?left (?:and|to) right",
    "y": rf"{REFLECT} (?:the hole )?(?:across|about) (?:the )?x axis|reversing y only|{REFLECT} (?:bosses )?top (?:and|to) bottom",
}
KIND = {
    "slot_x": r"horizontal (?:through )?slot|slot along x|x (?:aligned|oriented) slot|opening elongated horizontally",
    "slot_y": r"vertical (?:through )?slot|slot along y|y (?:aligned|oriented) slot|opening elongated vertically",
    "hole": r"bored opening",
    "counterbore": r"counterbore(?:d)?",
    "countersink": r"countersink|countersunk",
}
UNCERTAIN = re.compile(
    r"\b(?:or|either|maybe|possibly|instead|not|except|unless|unsure|optional|if|whether|perhaps|without|avoid|never|no mirror|no reflection|uncertain|alternatively|might|could be|versus|vs)\b|\?|n't"
)


def _matches(patterns, sentence):
    return {
        value for value, pattern in patterns.items() if re.search(rf"\b(?:{pattern})\b", sentence)
    }


def _facts(sentence):
    """Return None on conflicting cues. Missing evidence leaves a field unconstrained."""
    fields = {"kind": _matches(KIND, sentence)}
    if re.search(r"\b(?:mirror\w*|reflect\w*|symmetric|reversing)\b", sentence):
        # Consume an explicit two-axis phrase before checking for conflicting directions.
        rest = re.sub(rf"\b(?:{MIRROR['both']})\b", " ", sentence)
        values = _matches({"x": MIRROR["x"], "y": MIRROR["y"]}, rest)
        if rest != sentence:
            values.add("both")
        if re.search(
            r"\b(?:no copies|only once|single|one only|and (?:the )?[xy] axis)\b", sentence
        ):
            return None
        fields["mirror"] = values
    for axis, edges in (("x", ("left", "right")), ("y", ("top", "bottom"))):
        fields[axis + "_from"] = _matches(
            {
                edge: rf"{edge} (?:edge distance|inset)|between the {edge} side and the hole center"
                for edge in edges
            },
            sentence,
        )
    if any(len(values) > 1 for values in fields.values()):
        return None
    return {k: next(iter(v)) for k, v in fields.items() if v}


def _aligned(text, proposal):
    """Require both coordinate bindings in one sentence per feature, in construction order."""
    features = proposal["request"]["features"]
    owners = {}
    for i, f in enumerate(features):
        for axis in ("x", "y"):
            key = f.get(axis)
            if not isinstance(key, str) or key in owners:
                return []
            owners[key] = (i, axis)
    spans = []
    start = 0
    for b in proposal.get("bindings", []):
        source = b.get("source", "").lower()
        if not source:
            return []
        match = re.compile(r"(?<![\w.])" + re.escape(source) + r"(?!\w)").search(text, start)
        pos = match.start() if match else -1
        if pos < 0:
            return []
        start = pos + len(source)
        if b["parameter"] in owners:
            spans.append((pos, *owners[b["parameter"]]))
    evidence = []
    start = 0
    for sentence in SENTENCE.split(text):
        end = start + len(sentence)
        coords = [(i, k) for pos, i, k in spans if start <= pos < end]
        start = end + 1
        if not coords:
            continue
        i = len(evidence)
        if i >= len(features) or sorted(coords) != [(i, "x"), (i, "y")]:
            return []
        sentence = " ".join(sentence.replace("centre", "center").split())
        facts = _facts(sentence)
        if facts is None or any(features[i].get(k) != v for k, v in facts.items()):
            return []
        evidence.append(dict(feature=i + 1, sentence=sentence, fields=facts))
    return evidence if len(evidence) == len(features) else []


def _conflict(candidate, evidence):
    fs = candidate["request"]["features"]
    if len(fs) != len(evidence):
        # Count is evidence only if every distinct instruction explicitly names its operation.
        if all("kind" in e["fields"] for e in evidence):
            return "feature count"
        return None
    for f, e in zip(fs, evidence, strict=True):
        for key, value in e["fields"].items():
            if f.get(key) != value:
                return f"feature {e['feature']} {key}"
    return None


def apply(prompt, proposal):
    """Return a new proposal with an audit trail. Keep the original candidates reviewable."""
    question = proposal.get("clarification")
    candidates = proposal.get("candidates", [])
    selected = proposal.get("selection", {}).get("selected")
    text = prompt.lower()
    evidence = []
    if (
        proposal.get("request")
        and not UNCERTAIN.search(text)
        and not any(c.get("reading") for c in candidates)
    ):
        evidence = _aligned(text, proposal)
    conflicts = {}
    if question and evidence:
        for c in candidates:
            if c["id"] != selected and (reason := _conflict(c, evidence)):
                conflicts[str(c["id"])] = reason
    remove = {
        f"Confirm the reflection direction for feature {e['feature']}."
        for e in evidence
        if "mirror" in e["fields"]
    }
    action = "ask" if question else "pass"
    if (
        question
        and len(candidates) > 1
        and selected in {c["id"] for c in candidates}
        and len(conflicts) == len(candidates) - 1
    ):
        action = "resolve"
        remove.add(question["question"])
        question = None
    questions = proposal.get("questions", [])
    policy = dict(
        action=action,
        evidence=evidence,
        conflicts=conflicts,
        removed=[q for q in questions if q in remove],
    )
    return proposal | dict(
        clarification=question, questions=[q for q in questions if q not in remove], policy=policy
    )
