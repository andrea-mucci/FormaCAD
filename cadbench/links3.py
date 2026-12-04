"""Train the shared-dimension translator on directions, possessives and edit intent."""

import random
from . import gen_data as d, links2

OUT = d.ROOT / "results/gen3"
WEIGHTS = d.ROOT / "weights/links3.pt"
FRAMES = {
    "train": """Whenever S changes, make T agree
T should follow any edits to S
Use S as the driving dimension for T
S is the master dimension for T
Let S govern T
T should be driven by S
S and T must stay identical
T is always the same as S
T gets its value directly from S
Keep T tied to S throughout edits
I want T to change in lockstep with S
If I edit S, update T to the same value
Carry S over to T
Give T the exact value used for S
Match T to S permanently
Take S and use it for T
Have T inherit S
Make S control T
T must be linked back to S
S sets T
Size T off S
For T, reuse S
Use a common parameter for S and T
S supplies the dimension for T
Make T read its value from S
T needs to equal S
Use S unchanged when defining T
Lock T to S
Base T on S
When resizing, hold T equal to S
Make T a copy of S
Tie the value of T to that of S""",
    "validation": """T is dictated by S
Whenever I resize S, please resize T to match
For T rely on the dimension already used for S""",
    "test": """Any adjustment to S should propagate directly to T
T should get whatever value S has
Let S be the dimension that determines T
I need T to stay in sync with S""",
}


def sample(r, split):
    i = r.randint(2, 16)
    owner = r.choice(["ref"] * 5 + ["parent", "plate"])
    a = d.identifier(r, i)
    b = {
        "ref": d.identifier(r, r.randrange(1, i)),
        "plate": r.choice(["stock", "plate", "base plate"]),
        "parent": r.choice(["parent", "parent boss", "supporting boss", "its parent"]),
    }[owner]
    field = r.choice(["diameter", "recess"] * 3 + ["height", "width", "length", "x", "y"])
    source = (
        r.choice(list(d.PLATE))
        if owner == "plate"
        else r.choice([field, field, "height", "diameter"])
    )

    def phrase(name, key, stock=False):
        label = r.choice((d.PLATE if stock else d.FIELDS)[key].split("|"))
        return r.choice(
            [
                f"{name}'s {label}",
                f"the {label} of {name}",
                f"{name} {label}",
                f"the {label} on {name}",
            ]
        )

    t = phrase(a, field)
    s = phrase(b, source, owner == "plate")
    # Replace only the marked placeholders, including in sentences starting with S or T.
    import re

    frame = r.choice(FRAMES[split].splitlines())
    rev = owner == "ref" and re.search(r"\b[ST]\b", frame)[0] == "S"
    text = re.sub(r"\b[ST]\b", lambda m: {"S": s, "T": t}[m[0]], frame)
    return dict(
        kind="link",
        text=text,
        tokens=[
            "bind",
            "ref1" if rev else "ref0",
            field,
            ("ref0" if rev else "ref1") if owner == "ref" else owner,
            source,
            "one",
            "zero",
        ],
    )


def datasets():
    previous = links2.datasets()
    deny = {d.fingerprint(x["text"]) for rows in previous.values() for x in rows}
    for path in (d.OUT / "exclude.txt", links2.OUT / "language-exclude.txt"):
        deny.update(path.read_text().splitlines())
    rng = random.Random(831)
    groups = {}
    for split, n, old in [("train", 4200, 5200), ("validation", 300, 300), ("test", 300, 0)]:
        rows = []
        while len(rows) < n:
            x = sample(rng, split)
            key = d.fingerprint(x["text"])
            if key not in deny:
                deny.add(key)
                rows.append(x)
        groups[split] = rows + rng.sample(previous[split], old)
    return groups


if __name__ == "__main__":
    links2.train(
        dataset=datasets,
        seed=831,
        initial=links2.WEIGHTS,
        weights=WEIGHTS,
        output=OUT / "links.json",
    )
