"""Train-only clause supervision from earlier synthetic language generators."""

from itertools import batched, islice
import random
import re

from . import position_plus, relative_plus, seat_data, unified

COUNT = 1600


def _encode(words, roles, tags):
    expected = unified.fields(tags["kind"], "rightangle" in words)
    if sorted(roles) != sorted(expected) or sum(w in ("@", "#") for w in words) != len(roles):
        raise ValueError("Replay clause and labels disagree")
    indices = iter(unified.ROLES.index(role) for role in roles)
    return (
        words,
        [next(indices) if w in ("@", "#") else -100 for w in words],
        [values.index(tags[k]) if k in tags else -100 for k, values in unified.HEADS.items()],
    )


def _single(rows):
    # parse requires two clauses. Adjacent clauses share no training context.
    for pair in batched(rows, 2):
        if len(pair) != 2 or any(row["split"] != "train" for row in pair):
            raise ValueError("Only paired training rows can be replayed")
        parsed = unified.parse(". ".join(row["text"] for row in pair))
        for row, (words, _) in zip(pair, parsed, strict=True):
            kind = row["kind"]
            tags = dict(kind="countersink" if kind in ("taper", "right_angle") else kind)
            if kind != "plate":
                tags.update(x_from="center", y_from="center", mirror="none")
            yield _encode(words, row["fields"], tags)


def _relative():
    rng = random.Random(848)
    accepted = 0
    for i in range(8000):
        row = relative_plus.variant(rng, "train", i)
        if row["split"] != "train":
            raise ValueError("Only relative training rows can be replayed")
        prompt = row["prompt"]
        # Some older mirror idioms use reserved link words or split one feature
        # across sentences. Exclude these without changing the source wording.
        if len(re.split(r"\.(?!\d)", prompt.rstrip("."))) != 2 or any(
            m[3] for m in unified.MARK.finditer(prompt)
        ):
            continue
        request = row["request"]
        for offset, (words, mentions) in zip((0, 3), unified.parse(prompt), strict=True):
            roles = row["bindings"][offset : offset + 3]
            if [v for _, v in mentions] != [request["parameters"][k] for k in roles]:
                raise ValueError("Relative measurement drift")
            tags = (
                dict(kind="plate")
                if set(roles) == set(unified.STOCK)
                else dict(kind="hole", **request["pattern"])
            )
            yield _encode(words, roles, tags)
        accepted += 1
        if accepted == COUNT:
            return
    raise ValueError("Insufficient compatible relative training rows")


def replay():
    """Yield 6,400 clause examples. No checkpoint or evaluation files are read."""
    # Call the exact training renderers directly. The combined legacy dataset
    # helpers also materialize validation and trial prompts for deduplication.
    rng = random.Random(177)
    yield from _single(
        dict(split="train", **position_plus.varied(rng, position_plus.KINDS[i % 4]))
        for i in range(COUNT)
    )
    yield from _relative()
    yield from _single(islice(seat_data.examples(), COUNT))
