"""Small contextual edit transformer and guarded compiler into dialog10 instructions."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import torch
from torch import nn

from . import dialog10 as d
from .hybrid_native import require

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/edit11.pt"
FIELDS = ("x", "y", "diameter", "length", "width", "height", "recess", "thickness", "depth")
ACTIONS = ("set", "increase", "decrease", "reject")
SLOTS = ("last", "earlier", "named", "global")
ALIASES = {
    "across": "diameter",
    "wide": "width",
    "long": "length",
    "high": "height",
    "thick": "thickness",
    "horizontal": "x",
    "vertical": "y",
}
DIRECTIONS = {"left": "x", "right": "x", "up": "y", "down": "y"}
LIMIT = 48
MIN_SCORE = 0.72


class Reader(nn.Module):
    """Jointly encode utterance and memory. Attend over candidate references."""

    def __init__(self, n):
        super().__init__()
        width = 48
        self.emb = nn.Embedding(n, width, padding_idx=0)
        self.pos = nn.Embedding(LIMIT, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 96, 0.08, batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.intent = nn.Linear(width, len(ACTIONS))
        self.field = nn.Linear(width, len(FIELDS))
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(2 * width, width)

    def forward(self, x):
        h = self.encoder(
            self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device)),
            src_key_padding_mask=x == 0,
        )
        q = h[:, 0]
        slots = h[:, 1:9].reshape(len(h), 4, -1)
        pointer = (self.key(slots) * self.query(q)[:, None]).sum(-1) / (q.shape[-1] ** 0.5)
        return self.intent(q), pointer, self.field(q)


def sequence(memory, words):
    return [
        "<edit>",
        *(
            token
            for s, field in zip(SLOTS, (*memory, "none", "none"), strict=True)
            for token in ("<" + s + ">", field)
        ),
        *words,
    ]


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = Reader(len(data["vocab"]))
    model.load_state_dict(data["state"])
    model.checkpoint_sha256 = sha256(Path(path).read_bytes()).hexdigest()
    return model.eval(), data["vocab"]


def memory(state):
    """Two distinct edited fields on the active undo branch."""
    keys = []
    for row in [state, *reversed(state["undo"])]:
        key = row["focus"]
        if key and key not in keys:
            keys.append(key)
            if len(keys) == 2:
                break
    return (keys + [None, None])[:2]


NUMBERS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty".split(),
        [*range(21), 30, 40, 50],
        strict=True,
    )
)
UNITS = {
    "millimeter": "mm",
    "millimetre": "mm",
    "centimeter": "cm",
    "centimetre": "cm",
    "inch": "in",
    "inches": "in",
}
UNITS.update({k + "s": v for k, v in list(UNITS.items()) if v != "in"})
WORDS = re.compile(r"[+-]?" + d.NUMBER + r"|[a-z]+[0-9]*|\"")
# Additional permitted words beyond the training vocabulary. Unknown words
# outside this set cause refusal, including unsupported operations and units.
FILLER = (
    set(
        """
will me my need want really just back as from here there do so well get let
have has had also previously pull move position coordinate needs new
some prefer correction meant adjust switch further result put now still then
again exactly move use mind kindly i can please this for on by to
""".split()
    )
    | set(ALIASES)
    | set(DIRECTIONS)
)


def tokenize(text, request):
    """Extract exactly one length, retaining lexical context for the model."""
    clean = (
        d.clean11(text)
        .replace("’", "'")
        .replace("i'd", "i would")
        .replace("let's", "let us")
        .replace("'s", "")
    )
    require(len(clean) <= 512 and not re.search(r"\d,\d", clean), "Give one unambiguous length.")
    clean = re.sub(
        r"\b(?:half (?:a |an )?|a half )(?=(?:inch|millimet|centimet|mm|cm))", "0.5 ", clean
    )
    clean = re.sub(
        r"\b(?:a )?quarter (?:of )?(?:a |an )?(?=(?:inch|millimet|centimet|mm|cm))", "0.25 ", clean
    )
    clean = re.sub(
        r"\b(?:another|a|an) (millimeter|millimetre|centimeter|centimetre|inch)\b",
        lambda m: ("another " if m[0].startswith("another") else "") + "1 " + m[1],
        clean,
    )
    # A return-to-context introduction carries no second independent edit.
    clean = re.sub(
        r"^go back to the (previous|earlier) (dimension|field|value) and (.+)$",
        r"\3 for the \1 \2",
        clean,
    )
    clean = re.sub(
        r"\bfeature (\d+)\b(?![.0-9]| (?:mm|cm|in|inch|millimet|centimet))", r"f\1", clean
    )
    clean = re.sub(r"\b(the |this |previous |earlier |last |that )one\b", r"\1item", clean)
    # Decimal points must be part of the captured literal. No skipped symbols.
    require(not WORDS.sub("", clean).strip(" ,?!"), "Use one simple measurement.")
    tokens = WORDS.findall(clean)
    values = [
        i for i, t in enumerate(tokens) if t in NUMBERS or re.fullmatch("[+-]?" + d.NUMBER, t)
    ]
    require(len(values) == 1, "Give exactly one length for a conversational edit.")
    i = values[0]
    raw = str(NUMBERS.get(tokens[i], tokens[i]))
    a = i
    if i and tokens[i - 1] in ("minus", "negative", "plus"):
        require(raw[0] not in "+-", "Use one sign.")
        raw = ("-" if tokens[i - 1] != "plus" else "") + raw
        a -= 1
    b = i + 1
    suffix = tokens[b] if b < len(tokens) else ""
    unit = UNITS.get(suffix, suffix)
    if unit in d.FACTORS and unit != "":
        b += 1
    else:
        unit = "mm"
    if suffix == "in" and b < len(tokens) and tokens[b] in FIELDS:
        raise ValueError("Ambiguous in. Spell out inches or give a metric unit.")
    require(
        not set(tokens[:a] + tokens[b:]) & (set(d.FACTORS) | set(UNITS)),
        "Use a single unit after the length.",
    )
    literal = raw + " " + unit
    d.length(literal)
    tokens = tokens[:a] + ["<value>"] + tokens[b:]
    names = {n for _, ns, _, _ in d.fields(request) for n in ns}
    owners = []
    words = []
    while tokens:
        pair = " ".join(tokens[:2])
        if len(tokens) >= 2 and pair in names:
            owners.append(pair)
            del tokens[:2]
            words.append("<owner>")
        elif tokens[0] in names:
            owners.append(tokens.pop(0))
            words.append("<owner>")
        else:
            words.append(tokens.pop(0))
    require(len(owners) <= 1, "Name a single feature.")
    return words, literal, owners[0] if owners else None


def scores(model, x):
    return [head.softmax(-1) for head in model(x)]


@torch.inference_mode()
def predict(state, text, path=WEIGHTS):
    words, literal, owner = tokenize(text, state["request"])
    entries = list(d.fields(state["request"]))
    by_key = {key: (aliases[0], field) for _, aliases, field, key in entries if key}
    keys = memory(state)
    # A driver such as pattern pitch can appear in the edit history without
    # owning a feature field. Dropping it would shift the meaning of "earlier".
    require(
        all(k is None or k in by_key for k in keys),
        "A recent parameter has no feature field. Use set parameter NAME to VALUE mm.",
    )
    roles = [by_key[k][1] if k else "none" for k in keys]
    model, vocab = load(path)
    unsupported = [w for w in words if w not in vocab and w not in FILLER]
    require(not unsupported, "Unsupported words in the proposed edit.")
    # Unsupported or contradictory content must not disappear as padding.
    require(
        not set(words)
        & {
            "not",
            "never",
            "or",
            "and",
            "without",
            "either",
            "if",
            "maybe",
            "unless",
            "later",
            "both",
            "except",
            "rather",
            "possibly",
            "twice",
            "radius",
            "around",
            "approximately",
            "about",
            "between",
            "repeat",
            "half",
            "double",
            "minus",
            "plus",
        },
        "Clarify this instruction before editing.",
    )
    require(
        not set(words) & {"check", "measure", "read", "enough", "is", "were"},
        "Ask for an explicit change.",
    )
    tokens = sequence(roles, words)
    require(len(tokens) <= LIMIT, "Shorten the edit.")
    x = torch.tensor([[vocab.get(t, 1) for t in tokens]])
    distributions = scores(model, x)
    action, slot, field = (
        labels[int(p.argmax())]
        for labels, p in zip((ACTIONS, SLOTS, FIELDS), distributions, strict=True)
    )
    trace = dict(
        checkpoint_sha256=model.checkpoint_sha256,
        action=action,
        slot=slot,
        field=field,
        memory=keys,
        owner=owner,
        length=literal,
        scores={
            name: round(float(p.max()), 3)
            for name, p in zip(("action", "slot", "field"), distributions, strict=True)
        },
    )
    require(
        action != "reject" and min(trace["scores"].values()) >= MIN_SCORE,
        "Uncertain edit. Name the field, operation and length.",
    )
    explicit = [ALIASES.get(w, w) for w in words if ALIASES.get(w, w) in FIELDS]
    require(len(explicit) <= 1, "Name one dimension.")
    if explicit:
        require(field == explicit[0], "Predicted field conflicts with the named dimension.")
    require((owner is not None) == (slot == "named"), "Name the intended feature more explicitly.")
    prior = bool(set(words) & {"previous", "earlier", "before"})
    current = bool(set(words) & {"it", "its", "same", "last", "current", "latest", "this", "that"})
    if not owner:
        if prior:
            require(slot == "earlier", "Specify the earlier feature.")
        elif current:
            require(slot == "last", "Specify the most recent feature.")
        elif slot in ("last", "earlier"):
            raise ValueError("Name the feature or refer to a recent edit.")
    else:
        require(not prior, "Use a feature name or a reference to an earlier edit.")
    if slot in ("last", "earlier"):
        i = SLOTS.index(slot)
        require(keys[i] is not None, "No matching earlier edit. Name the feature.")
        owner = by_key[keys[i]][0]
        if not explicit and not set(words) & DIRECTIONS.keys():
            require(field == roles[i], "Name the intended dimension explicitly.")
    if slot in ("named", "global"):
        require(explicit or set(words) & DIRECTIONS.keys(), "Specify which dimension to edit.")
    direction = [w for w in words if w in DIRECTIONS]
    require(len(direction) <= 1, "Give one movement direction.")
    if direction and set(words) & {"shift", "move", "slide", "push", "pull"}:
        require(
            field == DIRECTIONS[direction[0]], "Movement direction conflicts with the target axis."
        )
    if direction and action != "set":
        expected = "increase" if direction[0] in ("right", "up") else "decrease"
        require(action == expected, "Check the intended direction.")
    absolute = words.index("<value>") > 0 and words[words.index("<value>") - 1] == "to"
    if absolute:
        require(action == "set", "Specify whether the number is an increment or a final value.")
    if "by" in words:
        require(action != "set", "Specify the sign of this increment.")
    for adjective, allowed in {
        "wider": {"width", "diameter"},
        "narrower": {"width", "diameter"},
        "taller": {"height"},
        "longer": {"length"},
        "shorter": {"length", "height"},
    }.items():
        if adjective in words:
            require(field in allowed, "Name the intended dimension.")
    # A directional verb cannot silently turn an increment into a new value.
    if not absolute:
        up = set(words) & {
            "increase",
            "raise",
            "add",
            "enlarge",
            "grow",
            "extra",
            "another",
            "bigger",
            "wider",
            "longer",
            "higher",
            "taller",
            "more",
        }
        down = set(words) & {
            "decrease",
            "lower",
            "reduce",
            "shrink",
            "trim",
            "shave",
            "smaller",
            "narrower",
            "shorter",
            "less",
        }
        require(not up or action == "increase", "Check the requested increase.")
        require(not down or action == "decrease", "Check the requested decrease.")
    phrase = ((owner + " ") if owner else "") + field
    targets = d.options(state["request"], phrase, state["focus"])
    require(targets, "That feature has no matching editable field.")
    # Resolve one known key explicitly. Keep ambiguous requests for the ordinary
    # clarification path, which can collect answers without recomputing a guess.
    if len(targets) == 1:
        phrase = "parameter " + targets[0]
    command = f"{action} {phrase} {'to' if action == 'set' else 'by'} {literal}"
    return command, trace
