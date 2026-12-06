"""Shared neural parser with typed angular measurements and split-sentence support."""

import hashlib
import json
import math
import random
import re
import time
from decimal import Decimal
import torch
from torch import nn
from . import unified as u
from .hybrid_native import require

ROOT = u.ROOT
OUT = ROOT / "results/general"
WEIGHTS = ROOT / "weights/general.pt"
NEW = ("tilted_x", "tilted_y", "bored_boss", "recessed_boss")
HEADS = u.HEADS | dict(kind=(*u.HEADS["kind"], *NEW))
ROLES = [*u.ROLES, "angle"]
# For concentric features, use one label for the outer circle and one for the inner.
ROLE_MAPS = {k: {"diameter": "mouth", "bore": "diameter"} for k in ("bored_boss", "recessed_boss")}
DEG = r"(?<![\w.+/-])([+-]?\d+(?:\.\d+)?)\s*(?:°|-?degrees?\b|deg\b)"
MARK = re.compile(u.MARK.pattern + "|" + DEG, re.I)
# These phrases describe replication, not a link to a parameter on a previous feature.
COPY = re.compile(
    r"\b(?:repeat(?=\s+(?:with the opposite|in all four))|matching(?=\s+through holes)|(?<=at the )same(?=\s+[xy]\b))",
    re.I,
)


def units(mentions):
    return [
        "link" if value is None else "angle" if re.fullmatch(DEG, src, re.I) else "length"
        for src, value in mentions
    ]


def fragments(prompt):
    require(
        isinstance(prompt, str) and 1 <= len(prompt) <= 6000 and not set("@#") & set(prompt),
        "Supply one plate and its features in plain text.",
    )
    out = []
    for raw in re.split(r";|\.(?!\d)", prompt.strip().removesuffix(".")):
        require(
            raw.strip() and len(u.ANGLE.findall(raw)) <= 1 and not re.search(r"[-+]\s+\d", raw),
            "Empty clause, duplicate angle or detached sign.",
        )
        mentions = []

        def sub(m):
            if m[3]:
                mentions.append((m[0], None))
                return " # "
            angle = m[4] is not None
            v = Decimal(m[4]) if angle else Decimal(m[1]) * u.UNITS[m[2].lower()]
            require(
                abs(v) <= 1000 and Decimal(str(float(v))) == v,
                "Measurement outside precision or size limits.",
            )
            if angle:
                require(abs(v) <= 45, "Tilt must be within ±45 degrees.")
            mentions.append((m[0], float(v)))
            return " degrees @ " if angle else " @ "

        text = MARK.sub(sub, COPY.sub("copy", u.ANGLE.sub(" rightangle ", raw)))
        require(
            not re.search(r"[^a-zA-Z@#\s,:=()\-]", text),
            "Use signed decimal lengths with units and explicit angles in degrees.",
        )
        words = re.findall("[a-z]+|[@#,]", text.lower().replace("centre", "center"))
        require(
            len(words) <= 120
            and not set(words)
            & set("not without except threaded radians subtract negative minus".split()),
            "Unsupported instruction.",
        )
        require(
            not (
                "rightangle" in words
                and set(words) & {"tilt", "tilted", "inclined", "rotation", "rotate"}
            ),
            "90 degrees is supported only as the included angle of a countersink.",
        )
        out.append((words, mentions))
    return out


def partitions(prompt):
    parts = fragments(prompt)
    require(2 <= len(parts) <= 24, "Supply a plate and at least one feature.")
    if len(parts) <= 17 and all(3 <= len(m) <= 6 for _, m in parts):
        return [parts]
    # A short description may spread a single hole and plate over several sentences.
    require(
        sum(len(m) for _, m in parts) == 6, "Group each feature and its dimensions in one sentence."
    )

    def join(group):
        return (sum((w + [","] for w, _ in group), [])[:-1], sum((m for _, m in group), []))

    paths = [
        [join(parts[:i]), join(parts[i:])]
        for i in range(1, len(parts))
        if sum(len(m) for _, m in parts[:i]) == 3
    ]
    require(paths, "Could not separate plate and feature dimensions.")
    return paths


def parse(prompt):
    return partitions(prompt)[0]


def example(words, roles, tags):
    mapping = ROLE_MAPS.get(tags["kind"], {})
    it = iter(mapping.get(r, r) for r in roles)
    require(sum(w in ("@", "#") for w in words) == len(roles), "Mention count mismatch.")
    return (
        words,
        [ROLES.index(next(it)) if w in ("@", "#") else -100 for w in words],
        [v.index(tags[k]) if k in tags else -100 for k, v in HEADS.items()],
    )


def labels(row):
    clauses = parse(row["prompt"])
    choices = []
    examples = []
    offset = 0
    for (w, m), f in zip(clauses, [dict(kind="plate"), *row["request"]["features"]], strict=True):
        roles = row["roles"][offset : offset + len(m)]
        offset += len(m)
        require(
            all(
                t == "link" or (r == "angle") == (t == "angle")
                for t, r in zip(units(m), roles, strict=True)
            ),
            "Angle and length labels disagree.",
        )
        tags = {k: f[k] for k in HEADS if k in f}
        choices.append((tags, roles))
        examples.append(example(w, roles, tags))
    a = u.assemble(clauses, choices)
    require(
        offset == len(row["roles"])
        and a["request"] == row["request"] | dict(edits=[])
        and [b["parameter"] for b in a["bindings"]] == row["bindings"],
        "Label mismatch " + row["id"],
    )
    return examples


def relative_examples():
    from . import relative_data, relative_plus

    rng = random.Random(691)
    for i in range(2600):
        row = (relative_data.render if i < 600 else relative_plus.variant)(rng, "train", i)
        names = row["bindings"]
        paths = partitions(row["prompt"])
        # If a mirror-only fragment sits between groups, attach it to the hole.
        paths.sort(key=lambda path: len(path[0 if "diameter" in names[:3] else 1][0]), reverse=True)
        for j, (words, m) in enumerate(paths[0]):
            roles = names[3 * j : 3 * j + 3]
            require(
                [v for _, v in m] == [row["request"]["parameters"][k] for k in roles],
                "Relative labels drifted.",
            )
            yield example(
                words,
                roles,
                dict(kind="hole", **row["request"]["pattern"])
                if "diameter" in roles
                else dict(kind="plate"),
            )


def paraphrases():
    """Generate additional labelled clauses from training grammar only."""
    rng = random.Random(729)
    pick = rng.choice
    for i in range(7000):
        kind = HEADS["kind"][1 + i % 12]
        right = kind == "countersink" and rng.random() < 0.5
        tags = dict(
            kind=kind,
            x_from=pick(HEADS["x_from"]),
            y_from=pick(HEADS["y_from"]),
            mirror=pick(HEADS["mirror"]),
        )
        names = {
            "hole": ["drill a round opening", "add a through bore"],
            "square": ["square aperture", "square through cut"],
            "slot_x": ["slot running horizontally", "elongated hole parallel to x"],
            "slot_y": ["slot running vertically", "elongated hole parallel to y"],
            "boss": ["raised round pad", "cylindrical boss"],
            "pocket": ["blind pocket", "round flat bottom recess"],
            "counterbore": ["stepped counterbore", "flat bottom counterbored opening"],
            "countersink": ["tapered seat countersink", "conical countersunk bore"],
            "bored_boss": ["raised boss with a through bore", "drill through the boss and base"],
            "recessed_boss": ["boss with a blind recess", "cut a pocket into the raised boss"],
        }
        axis = kind[-1]
        title = pick(
            names.get(kind, ["inclined hole", "drill at an angle", "slanted through hole"])
        )
        if right:
            title += " rightangle"
        mirror = pick(
            dict(
                none=["", "single", "no reflection"],
                x=["mirror left and right", "reflect in the vertical axis", "opposite x signs"],
                y=["mirror top and bottom", "reflect in the horizontal axis", "opposite y signs"],
                both=["mirror both ways", "four symmetric copies", "reflect across both axes"],
            )[tags["mirror"]]
        )
        chunks = [(title, None), (mirror, None)]
        for role in u.fields(kind, right):
            if role in ("x", "y"):
                edge = tags[role + "_from"]
                phrase = (
                    pick([role + " @", role + " coordinate @", "@ along " + role + " from center"])
                    if edge == "center"
                    else pick(
                        [
                            "@ in from the " + edge,
                            "@ from " + edge + " edge",
                            edge + " margin @",
                            "measured from " + edge + " @",
                        ]
                    )
                )
            elif role == "angle":
                phrase = pick(
                    [
                        "rotate degrees @ about " + axis,
                        "tilt about the global " + axis + " axis by degrees @",
                        "degrees @ around " + axis,
                        "inclined degrees @ about " + axis,
                    ]
                )
            else:
                label = pick(
                    dict(
                        diameter=["outside diameter", "outer diameter", "external diameter"]
                        if kind in ROLE_MAPS
                        else ["diameter", "through diameter", "bore diameter"],
                        bore=["inner diameter", "central bore", "bore diameter", "inside diameter"],
                        mouth=[
                            "outer diameter",
                            "larger diameter",
                            "mouth diameter",
                            "seat diameter",
                        ],
                        recess=["depth", "recess depth", "pocket depth"],
                        height=["height", "rise"],
                        width=["width"],
                        length=["length"],
                        side=["side", "side length"],
                    )[role]
                )
                phrase = pick(
                    [
                        label + " @",
                        "@ " + label,
                        label + " of @",
                        "set " + label + " to @",
                        "# previous " + label,
                        "# " + label + " as before",
                    ]
                )
            chunks.append((phrase, role))
        rng.shuffle(chunks)
        words = pick([" , ", " and ", " "]).join(t for t, _ in chunks if t).split()
        yield example(words, [r for _, r in chunks if r], tags)


def supervision():
    from . import unified_data, general_data, unified_replay

    for source, rows in [("original", unified_data.data()), ("advanced", general_data.data())]:
        for r in rows:
            if r["split"] in ("train", "validation"):
                for e in labels(r):
                    yield source, r["split"], e
    # Original role and category indices are an unchanged prefix of this vocabulary.
    for w, y, t in unified_replay.replay():
        yield "replay", "train", (["center" if s == "centre" else s for s in w], y, t)
    for e in paraphrases():
        yield "paraphrases", "train", e
    for e in relative_examples():
        yield "relative", "train", e


def train(epochs=14):
    from collections import Counter

    start = time.monotonic()
    torch.manual_seed(813)
    torch.set_num_threads(4)
    sets = {"train": [], "validation": []}
    counts = Counter()
    digest = hashlib.sha256()
    for source, split, e in supervision():
        counts[source + "/" + split] += 1
        digest.update(json.dumps([source, split, e]).encode())
        sets[split].append(e)
    vocab = {w: i + 2 for i, w in enumerate(sorted({w for ws, _, _ in sets["train"] for w in ws}))}
    model = u.Net(len(vocab) + 2, ROLES, HEADS)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    pad = nn.utils.rnn.pad_sequence
    for k, rows in sets.items():
        sets[k] = (
            pad([u.encode(w, vocab) for w, _, _ in rows], True),
            pad([torch.tensor(y) for _, y, _ in rows], True, -100),
            torch.tensor([t for _, _, t in rows]),
        )
    history = []
    best = math.inf
    OUT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.parent.mkdir(exist_ok=True)
    for epoch in range(1, epochs + 1):
        metrics = dict(epoch=epoch)
        if epoch > epochs - 4:
            opt.param_groups[0]["lr"] = 0.0008
        for k, (x, y, t) in sets.items():
            training = k == "train"
            model.train(training)
            total = 0.0
            with torch.set_grad_enabled(training):
                for idx in torch.randperm(len(x)).split(192):
                    z = x[idx]
                    if training:
                        rate = torch.where(z == vocab[","], 0.18, 0.035)
                        z = z.masked_fill(
                            (torch.rand(z.shape) < rate) & (z > 1) & (y[idx] == -100), 1
                        )
                    r, heads = model(z)
                    ce = nn.functional.cross_entropy
                    loss = ce(r.transpose(1, 2), y[idx]) + sum(
                        ce(h, target, reduction="sum") / len(idx)
                        for h, target in zip(heads, t[idx].T, strict=True)
                    )
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += float(loss.detach()) * len(idx)
            metrics[k] = total / len(x)
        print(metrics, flush=True)
        history.append(metrics)
        if metrics["validation"] < best:
            best = metrics["validation"]
            selected = epoch
            torch.save(
                dict(vocab=vocab, state=model.state_dict(), roles=ROLES, heads=HEADS), WEIGHTS
            )
    report = dict(
        seed=813,
        counts=counts,
        parameters=sum(p.numel() for p in model.parameters()),
        supervision_sha256=digest.hexdigest(),
        checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        selected=selected,
        history=history,
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
    )
    (OUT / "model.json").write_text(json.dumps(report, indent=2) + "\n")


def question(index, chosen, other):
    tags, roles = chosen
    alt, fields = other
    for key, label in [
        ("kind", "operation"),
        ("x_from", "X origin"),
        ("y_from", "Y origin"),
        ("mirror", "reflection"),
    ]:
        if tags.get(key) != alt.get(key):
            return f"Clause {index}: should the {label} be {tags[key]} or {alt[key]}?"
    for j, (a, b) in enumerate(zip(roles, fields, strict=True), 1):
        if a != b:
            return f"Clause {index}: does measurement {j} specify {a} or {b}?"
    return None


def normalize_spatial(words):
    """Express equivalent centerline terminology in the training vocabulary."""
    text = " ".join(words)
    text = re.sub(r"\b(?:center line|mid line|midline)\b", "centerline", text)
    text = re.sub(
        r"\b(?:mirror|reflect|flip)(?: (?:it|this|the feature))? (?:across|over|in|about) (?:the )?(vertical|horizontal) (?:centerline|axis)\b",
        r"reflect about \1 centerline",
        text,
    )
    return text.split()


class Parser:
    def __init__(self, checkpoint):
        require(
            checkpoint["roles"] == ROLES and checkpoint["heads"] == HEADS,
            "Incompatible general checkpoint.",
        )
        self.vocab = checkpoint["vocab"]
        self.net = u.Net(len(self.vocab) + 2, ROLES, HEADS)
        self.net.load_state_dict(checkpoint["state"])
        self.net.eval()

    def candidates(self, clauses, limit):
        x = nn.utils.rnn.pad_sequence([u.encode(w, self.vocab) for w, _ in clauses], True)
        roles, tags = self.net(x)
        rs = roles.log_softmax(-1).tolist()
        ts = [t.log_softmax(-1).tolist() for t in tags]
        eligible = [
            i
            for i, (w, m) in enumerate(clauses)
            if len(m) == 3 and "rightangle" not in w and set(units(m)) == {"length"}
        ]
        require(eligible, "Which three explicit dimensions define the plate?")
        stock = max(eligible, key=lambda i: ts[0][i][0] - max(ts[0][i][1:]))
        options = []
        for i, (words, m) in enumerate(clauses):
            scores = [
                dict(zip(ROLES, rs[i][j], strict=True))
                for j, w in enumerate(words)
                if w in ("@", "#")
            ]
            heads = {
                k: dict(zip(v, t[i], strict=True))
                for (k, v), t in zip(HEADS.items(), ts, strict=True)
            }
            options.append(u.ranked(words, scores, heads, i == stock, limit, units(m), ROLE_MAPS))
        a = u.decode(clauses, options, limit)
        questions = []
        # Ask about a close alternative only if it also passes geometric checks.
        selected = []
        features = iter(a["request"]["features"])
        offset = 0
        for i, (_, m) in enumerate(clauses):
            f = dict(kind="plate") if i == stock else next(features)
            selected.append(
                (
                    {k: f[k] for k in HEADS if k in f},
                    tuple(b["field"] for b in a["bindings"][offset : offset + len(m)]),
                )
            )
            offset += len(m)
        for i, choices in enumerate(options):
            base = next(s for s, c in choices if c == selected[i])
            for score, c in choices:
                if score < base - 2:
                    break
                if c == selected[i]:
                    continue
                try:
                    u.compile_graph(
                        u.assemble(clauses, selected[:i] + [c] + selected[i + 1 :])["request"]
                    )
                except ValueError:
                    continue
                questions.append(question(i + 1, selected[i], c))
                break
        for index, (feature, _) in enumerate(selected, 1):
            if feature["kind"].startswith("tilted_"):
                axis = feature["kind"][-1].upper()
                if not re.search(
                    r"\b(?:about|around|on|along|rotate|rotation|axis)\s+(?:the\s+)?"
                    + axis
                    + r"\b|\b"
                    + axis
                    + r"[ -]+axis\b",
                    " ".join(clauses[index - 1][0]),
                    re.I,
                ):
                    questions.append(
                        f"Clause {index}: is {axis} the intended rotation axis, using the right-hand rule?"
                    )
        return a, questions

    @torch.inference_mode()
    def inspect(self, prompt, limit=32, normalize=True):
        require(type(limit) is int and 1 <= limit <= 128, "Invalid search limit.")
        proposals = []
        errors = []
        for clauses in partitions(prompt):
            normalized = [(normalize_spatial(w), m) for w, m in clauses] if normalize else clauses
            try:
                a, q = self.candidates(normalized, limit)
                a["normalized_clauses"] = [
                    dict(original=" ".join(w), normalized=" ".join(n))
                    for (w, _), (n, _) in zip(clauses, normalized, strict=True)
                    if w != n
                ]
                proposals.append((a, q, clauses))
            except ValueError as exc:
                errors.append(str(exc))
        if not proposals:
            raise ValueError(errors[0])
        a, q, clauses = max(proposals, key=lambda item: item[0]["score"])
        if any(b["request"] != a["request"] for b, _, _ in proposals):
            q.append("Which sentences describe the plate and which describe the hole?")
        if a["repairs"]:
            q.append(
                "Do the revised assignments below match your intended dimensions and placement?"
            )
        unknown = sorted({w for words, _ in clauses for w in words if w not in self.vocab})
        warnings = [
            "Verify the proposed operations, units and links before export. The score is uncalibrated."
        ]
        if unknown:
            warnings.append("Unfamiliar words: " + ", ".join(unknown))
        if a["score"] < 0.85 and not q:
            q.append("Can you confirm the operation and coordinate origins for each feature?")
        return dict(
            prompt=prompt, mode="general", review_required=True, questions=q, warnings=warnings, **a
        )


def load(path=WEIGHTS):
    return Parser(torch.load(path, map_location="cpu", weights_only=True))


if __name__ == "__main__":
    train()
