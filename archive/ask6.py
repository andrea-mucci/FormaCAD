"""Learn when a single orientation or reflection disagreement can go straight to review."""

from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
import re

import torch
from torch import nn

from . import policy5, search4

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/ask6.pt"
LABELS = ("ask", "slot_x", "slot_y", "none", "x", "y", "both")
SIZE = 2048
DOUBT = re.compile(
    r"\b(?:undecided|unknown|doubt|tentatively|alternately|uncertainly|could|can be|unspecified|unclear|tentative|uncertain|unsure|tbd|potentially|possibly|perhaps|alternative|alternatives|choose|depends|undetermined|don't|cannot|can't|cancel|ignore|omit|rather|except|unless|ambiguous|uncertainty|decide|nothing|no)\b|[/]|n't",
    re.I,
)
# Detect presence or conflict of directional language, without translating it into a CAD value.
DIRECTION = re.compile(
    r"\b(?:horizontal(?:ly)?|vertical(?:ly)?|(?:parallel to|along|aligned with|parallel with|in the direction of) (?:the )?[xy]|[xy] aligned|(?:left to right|right to left|top to bottom|bottom to top|up the page|down the page|across the page))\b"
)
REFLECTION = re.compile(
    r"\b(?:both [xy] signs|both (?:axes|cent(?:er|re)lines)|(?:all )?four quadrants|other three quadrants|above and below|left and right|left to right|top to bottom|reversing [xy]|(?:across|about) (?:the )?(?:[xy]|horizontal|vertical) (?:axis|cent(?:er|re) ?line)|single|just once|only once|one instance)\b"
)
SLOT = re.compile(r"\b(?:slot|oblong)\b")


def normalize(text):
    return " ".join(re.findall(r"[a-z]+", text.lower()))


def eligible(field, text):
    s = normalize(text)
    if field == "kind":
        return (
            len(SLOT.findall(s)) == 1
            and len(DIRECTION.findall(s)) == 1
            and not re.search(
                r"\b(?:near|beside|by|from|to) (?:the )?(?:horizontal|vertical) (?:edge|face|side|line|axis)\b",
                s,
            )
            and not re.search(
                r"\b(?:mirror\w*|reflect\w*|perpendicular|normal|rotate\w*|transverse|across the axis)\b",
                s,
            )
        )
    return len(REFLECTION.findall(s)) == 1 and not re.search(
        r"\b(?:diagonal|rotate\w*|perpendicular)\b", s
    )


def encode(field, sentence):
    # Ignore magnitudes. Field-specific n-grams distinguish orientation from reflection.
    words = normalize(sentence).split()
    x = torch.zeros(SIZE)
    for n in range(1, 5):
        for i in range(len(words) - n + 1):
            raw = (field + " " + " ".join(words[i : i + n])).encode()
            j = int.from_bytes(blake2b(raw, digest_size=4).digest(), "little") % SIZE
            x[j] = 0.12
    # Give direction words their own stronger channel. This stops unrelated
    # coordinate and stock phrases from dominating the axis decision.
    cue = DIRECTION if field == "kind" else REFLECTION
    for phrase in cue.findall(" ".join(words)):
        tokens = phrase.split()
        for n in range(1, len(tokens) + 1):
            for i in range(len(tokens) - n + 1):
                raw = ("cue " + field + " " + " ".join(tokens[i : i + n])).encode()
                j = int.from_bytes(blake2b(raw, digest_size=4).digest(), "little") % SIZE
                x[j] = 1
    return x


def network():
    return nn.Sequential(nn.Linear(SIZE, 48), nn.ReLU(), nn.Linear(48, len(LABELS)))


@lru_cache
def load(path=WEIGHTS):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1 or tuple(state["labels"]) != LABELS:
        raise ValueError("Unrecognized clarification checkpoint")
    net = network()
    net.load_state_dict(state["state"])
    return net.eval(), state["threshold"]


def difference(proposal):
    """Require exactly one supported categorical change with identical numeric bindings."""
    cs = proposal.get("candidates", [])
    if len(cs) != 2 or len({c["id"] for c in cs}) != 2:
        return None
    selected = proposal.get("selection", {}).get("selected")
    first = next((c for c in cs if c["id"] == selected), None)
    if first is None or first["request"] != proposal["request"]:
        return None
    other = next(c for c in cs if c is not first)

    def binding(a):
        return [(b.get("parameter"), b.get("source")) for b in a.get("bindings", [])]

    if (
        not binding(first)
        or binding(first) != binding(other)
        or binding(first) != binding(proposal)
    ):
        return None
    a, b = first["request"], other["request"]
    fs, gs = a["features"], b["features"]
    if len(fs) != len(gs) or a | dict(features=gs) != b:
        return None
    diffs = [
        (i, k, f.get(k), g.get(k))
        for i, (f, g) in enumerate(zip(fs, gs, strict=True))
        for k in f.keys() | g.keys()
        if f.get(k) != g.get(k)
    ]
    if len(diffs) != 1:
        return None
    i, field, v, w = diffs[0]
    allowed = {"kind": {"slot_x", "slot_y"}, "mirror": {"none", "x", "y", "both"}}
    if field not in allowed or not {v, w} <= allowed[field]:
        return None
    evidence = proposal.get("policy", {}).get("evidence", [])
    if len(evidence) != len(fs) or evidence[i]["feature"] != i + 1:
        return None
    return i, field, v, w, evidence[i]["sentence"]


@torch.inference_mode()
def decide(prompt, proposal, model=None):
    cs = proposal.get("candidates", [])
    if len(cs) < 2:
        return dict(decision="pass", reason="no competing choices")
    if (
        policy5.UNCERTAIN.search(prompt.lower())
        or DOUBT.search(
            prompt
            if proposal.get("clarification")
            else re.sub(r"\bno copies\b", "", prompt, flags=re.I)
        )
        or any(c.get("reading") for c in cs)
    ):
        return dict(decision="ask", reason="alternative or uncertain wording")
    if not proposal.get("clarification"):
        return dict(decision="pass", reason="already resolved")
    diff = difference(proposal)
    if not diff:
        return dict(decision="ask", reason="outside single-field scope")
    i, field, v, w, sentence = diff
    net, threshold = model or load()
    probs = net(encode(field, sentence)).softmax(-1)
    score = float(probs.max())
    label = LABELS[int(probs.argmax())]
    allowed = eligible(field, sentence)
    reason = (
        "missing or conflicting directional cues"
        if not allowed
        else "prediction does not support default"
        if label != v
        else "below validation cutoff"
        if score < threshold
        else "supported default"
    )
    return dict(
        decision="resolve" if allowed and label == v and score >= threshold else "ask",
        reason=reason,
        feature=i + 1,
        field=field,
        selected=v,
        alternative=w,
        prediction=label,
        score=round(score, 6),
        threshold=threshold,
    )


def apply(prompt, proposal):
    """Keep the selected graph and alternatives. Change only the need for an answer."""
    info = decide(prompt, proposal)
    policy = proposal.get("policy", {}) | dict(learned=info)
    result = proposal | dict(policy=policy)
    if info["decision"] == "resolve":
        q = proposal["clarification"]["question"]
        policy.update(action="resolve", removed=[*policy.get("removed", []), q])
        result.update(
            clarification=None, questions=[s for s in proposal.get("questions", []) if s != q]
        )
    elif info["decision"] == "ask" and not proposal.get("clarification"):
        # An uncertainty marker can veto a previous automatic choice.
        q = search4.clarify(proposal["candidates"])
        policy.update(
            action="ask", removed=[s for s in policy.get("removed", []) if s != q["question"]]
        )
        result.update(clarification=q, questions=[q["question"], *proposal.get("questions", [])])
    return result
