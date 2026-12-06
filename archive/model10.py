"""Dimension-aware decoding for the cross-feature pointer transformer."""

import torch

from . import model9 as m
from .hybrid_native import require

WEIGHTS = m.WEIGHTS.with_name("model10.pt")
ASK = m.ASK
replay = m.replay
SIZE = {
    "across": "diameter",
    "high": "height",
    "long": "length",
    "wide": "width",
    "thick": "thickness",
}
MEASURES = {"diameter", "width", "height", "length", "depth", "thickness"}
REFERENCES = {"link", "align", "keep", "match", "same", "opposite"}
PREPOSITION = (
    "Read spaced ‘in’ before a dimension name as a preposition. Check the unit or spell out inches."
)


def load(path=WEIGHTS):
    return m.load(path)


def scan(text):
    """Keep original character positions, including explicit unit spellings."""
    ts = m.scan(text)
    for i, token in enumerate(ts[1:-1], 1):
        # Attached "in", spelled-out inches and "diameter 2 in" are units.
        # A spaced "in diameter" can be English syntax. Only use that
        # interpretation with metric context and another implicit measurement.
        if (
            token.word == "in"
            and text[token.start : token.end].lower() == "in"
            and ts[i - 1].word == "<n>"
            and token.start > ts[i - 1].end
            and ts[i + 1].word in MEASURES
            and text[token.end : ts[i + 1].start].isspace()
            and not (i + 2 < len(ts) and ts[i + 2].word in ("<n>", "is", "of"))
            and any(t.word in ("mm", "cm") for t in ts)
        ):
            original = ts[:]
            ts[i] = token._replace(word="preposition")
            try:
                units(original)
            except ValueError:
                continue
            # Both readings may be valid, e.g. a fully unit-labelled drawing.
            raise ValueError("Ambiguous ‘in’. Spell out inches or give a metric suffix.")
    return ts


def units(ts):
    """A stated default applies to bare values. A local unit always wins."""
    words = [t.word for t in ts]
    defaults = []
    for i, w in enumerate(words):
        if w not in m.w.MM:
            continue
        j = i - 1
        if j >= 0 and words[j] in ("inside", "are", "is"):
            j -= 1
        if j >= 0 and words[j] in (
            "dimension",
            "dimensions",
            "measurements",
            "units",
            "sizes",
            "default",
        ):
            defaults.append(i)
    require(len({words[i] for i in defaults}) <= 1, "Conflicting default units.")
    return m.units(ts, default=defaults[0] if defaults else None)


def _tokens(ts):
    """Remove non-semantic modifiers before attention. Retain all evidence."""
    drop = {"always", "be", "circular", "cylindrical", "preposition", "measuring"}
    start = 0
    for i, t in enumerate(ts[:7]):
        if t.word == ".":
            if (
                i > 1
                and ts[i - 1].word in m.w.MM
                and all(
                    v.word
                    in (
                        "all",
                        "dimensions",
                        "measurements",
                        "units",
                        "sizes",
                        "default",
                        "inside",
                        "are",
                        "is",
                    )
                    for v in ts[: i - 1]
                )
            ):
                start = i + 1
            break
    return [i for i, t in enumerate(ts) if i >= start and t.word not in drop]


def _label(words, i):
    """Read high-specificity field names around a value or link verb."""
    word = words[i]
    j = i - 1
    while j >= 0 and words[j] in (
        "is",
        "of",
        "to",
        "should",
        "stay",
        "stays",
        "be",
        "the",
        "must",
        "will",
        "at",
        "fixed",
    ):
        j -= 1
    prefix = words[j] if j >= 0 else None
    if word == "<n>":
        # A separator in "18 x 12" does not label the second number X.
        if prefix == "x" and j > 0 and words[j - 1] == "<n>":
            prefix = None
        k = i + 1
        if k < len(words) and words[k] in m.w.MM:
            k += 1
        following = words[k] if k < len(words) else None
        if following in SIZE:
            return SIZE[following]
        if following == "diameter" and prefix not in m.w.ROLES:
            return "diameter"
    elif word in REFERENCES:
        if word in ("link", "keep", "match", "align"):
            for k in range(i + 1, min(i + 8, len(words))):
                if words[k] in ("to", "as", "with", ".", "<n>"):
                    if words[k] in ("to", "as", "with") and words[k - 1] in m.w.ROLES:
                        return words[k - 1]
                    break
    else:
        return None
    return prefix if prefix in m.w.ROLES else None


def _constrain(ts, heads):
    """Constrain role logits with explicit dimension names, preserving raw scores."""
    words = [t.word for t in ts]
    raw = heads[0]
    tags = raw.clone()
    feature_positions = [i for i, w in enumerate(words) if w in m.NOUN and w != "plate"]
    for i, w in enumerate(words):
        label = _label(words, i)
        if w == "keep" and "opposite" in words[i + 1 : i + 6]:
            between = words[i + 1 : words.index("opposite", i + 1)]
            if not any(v in REFERENCES or v in (".", "<n>") for v in between):
                label = "outside"
        if not label:
            continue
        if label == "depth" and feature_positions and i > feature_positions[0]:
            label = "recess"
        # Never manufacture a link from an unrecognized verb.
        if w != "<n>" and label != "outside" and m.TAGS[int(raw[0, i].argmax())] not in m.w.ROLES:
            continue
        tags[0, i].fill_(-1e4)
        tags[0, i, m.TAGS.index(label)] = 0
    # Explicit owners and sources can constrain either pointer independently.
    # The original logits remain available in the review trace.
    owner, source = heads[1].clone(), heads[3].clone()
    anchors = [
        (i, m.TAGS[int(t.argmax())][3:])
        for i, t in enumerate(tags[0])
        if m.TAGS[int(t.argmax())].startswith("op:")
    ]
    ops = [op for i, op in anchors]
    require(3 <= len(ops) <= 4 and ops[0] == "plate", ASK)

    def select(scores, i, index):
        if index is not None:
            scores[0, i].fill_(-1e4)
            scores[0, i, index] = 0

    # A single-feature sentence with a parenthesized center binds that pair
    # to its only operation, even when the coordinates precede the noun.
    start = 0
    for stop, w in enumerate([*words, "."]):
        if w not in (".", "?", "!"):
            continue
        sentence = words[start:stop]
        local = [j for j, (i, _) in enumerate(anchors) if start <= i < stop]
        named = sum(t in m.NOUN or t in ("ref1", "ref2", "ref3") for t in sentence)
        if len(local) == 1 and named == 1 and sentence.count("(") == 1 and ")" in sentence:
            a, b = sentence.index("(") + 1, sentence.index(")")
            pair = [start + j for j in range(a, b) if sentence[j] == "<n>"]
            if len(pair) == 2 and all(t == "<n>" or t in m.w.MM for t in sentence[a:b]):
                for pos in pair:
                    select(owner, pos, local[0])
        for i in range(start, stop):
            if words[i] not in ("link", "match", "keep", "align") or not _label(words, i):
                continue
            split = next((j for j in range(i + 1, stop) if words[j] in ("to", "as", "with")), None)
            if split is None or any(t in ("<n>", "and") for t in words[i + 1 : stop]):
                continue
            target = m._resolve(words[i + 1 : split], ops)
            if target:
                select(owner, i, target)
                select(source, i, m._resolve(words[split + 1 : stop], ops[:target]))
        start = stop + 1
    return tags, owner, heads[2], source


@torch.inference_mode()
def predict(text, path=WEIGHTS):
    ts = scan(text)
    require(not m.BLOCK.search(text), ASK)
    mapping = units(ts)
    kept = _tokens(ts)
    require(len(kept) >= 4, ASK)
    tokens = [ts[i] for i in kept]
    net, vocab = load(path)
    x = torch.tensor([[vocab.get(t.word, 1) for t in tokens]])
    heads = net(x)
    constrained = _constrain(tokens, heads)
    selected, trace = m._assign(tokens, constrained)
    labels = [[0, -100, -100, -100] for _ in ts]
    for j, (i, label) in enumerate(zip(kept, selected, strict=True)):
        labels[i] = label
        if label[1] < 0:
            continue
        # The shared solver floors probabilities for numerical stability.
        # Do not allow that floor to make a forbidden assignment feasible.
        require(float(constrained[1][0, j, label[1]]) > -1e4, ASK)
        key = m.w.name(label[1], m.TAGS[label[0]])
        score = heads[0][0, j].softmax(-1)
        trace[key]["role_score"] = round(float(score[label[0]]), 5)
        trace[key]["raw_role"] = m.TAGS[int(score.argmax())]
        for name, k in (("owners", 1), ("sources", 3)):
            n = len(trace[key][name] or [])
            if n:
                trace[key][name] = [round(float(v), 5) for v in heads[k][0, j].softmax(-1)[:n]]
    candidate = m._compile(text, ts, labels, unit_map=mapping)
    candidate["trace"]["pointers"] = trace
    if any(t.word == "preposition" for t in ts):
        candidate["warnings"].append(PREPOSITION)
    return candidate | dict(route="model10", source="dimension-aware cross-feature transformer")
