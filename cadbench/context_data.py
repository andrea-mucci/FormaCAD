"""Reproducible whole-design supervision with counterfactual parent attachments."""

import random

COUNTS = dict(train=3500, validation=200, context=64)
# Compare immutable nominal dimensions. The resulting feature ID stays bound after edits.
RANK = {
    "leftmost": ("x", min),
    "rightmost": ("x", max),
    "tallest": ("height", max),
    "shortest": ("height", min),
    "widest": ("diameter", max),
    "narrowest": ("diameter", min),
    "earliest": ("order", min),
    "latest": ("order", max),
}
RELATIONS = tuple(RANK)
CHILDREN = ("boss_hole", "boss_pocket")


def _layout(rng, n, relation, distract, second):
    xs = rng.sample([-108, -36, 36, 108], n)
    heights = rng.sample(range(8, 23), n)
    diameters = rng.sample(range(32, 51, 2), n)
    ops = [
        ("boss", dict(x=x + rng.randint(-5, 5), y=rng.randint(-23, 18), height=h, diameter=d), None)
        for x, h, d in zip(xs, heights, diameters, strict=True)
    ]
    if distract:
        # The order contrast moves the end boss across all the other bosses.
        pos = {"earliest": n, "latest": 0}.get(relation, rng.randint(0, n))
        ops.insert(pos, ("hole", dict(x=rng.randint(-70, 70), y=65, diameter=7), None))
    first = rng.choice(CHILDREN)
    for j, kind in enumerate([first, CHILDREN[1 - CHILDREN.index(first)]] if second else [first]):
        dims = dict(
            x=(1 - 2 * j) * rng.randint(5, 7), y=rng.randint(-3, 3), diameter=rng.randint(4, 7)
        )
        if kind == "boss_pocket":
            dims["recess"] = rng.randint(3, 7)
        ops.append((kind, dims, rng.choice(RELATIONS) if j else relation))
    return ops


def _contrast(ops, relation):
    other = [(k, d.copy(), r) for k, d, r in ops]
    field, _ = RANK[relation]
    if field == "order":
        end = sum(k == "boss" for k, _, _ in ops)
        other[0], other[end] = other[end], other[0]
    else:
        bosses = [d for k, d, _ in other if k == "boss"]
        lo = min(bosses, key=lambda d: d[field])
        hi = max(bosses, key=lambda d: d[field])
        lo[field], hi[field] = hi[field], lo[field]
    return other


def _render(seed, ops, held):
    rng = random.Random(seed)
    p = dict(width=rng.randrange(308, 351, 2), depth=168, thickness=rng.randint(12, 19))
    features, clauses, roles, bindings, edits = [], [], [], [], []
    titles = {
        "plate": ("Plate", "Rectangular base", "Start with a plate"),
        "boss": ("Round boss", "Add a boss", "Raise a cylindrical boss"),
        "hole": ("Through hole", "Drill through", "Hole"),
        "boss_hole": (
            "Drill through the boss and plate",
            "Boss through hole",
            "Cut a through bore",
        ),
        "boss_pocket": ("Blind pocket", "Boss pocket", "Cut a blind hole in the boss"),
    }
    bosses = []
    links = []
    for i, (kind, dims, relation) in enumerate([("plate", p.copy(), None), *ops]):
        # Separate per-kind random streams keep child wording fixed in every contrast.
        local = random.Random(f"{seed}-{kind}-{sum(f['kind'] == kind for f in features)}")
        f = dict(kind=kind, x_from="center", y_from="center", mirror="none")
        chunks = []
        if relation:
            field, select = RANK[relation]
            parent = select(
                bosses, key=lambda b: b if field == "order" else p[features[b - 1][field]]
            )
            f["parent"] = parent
            links.append((parent, i, field))
            attach = (
                local.choice(("use the {} boss as support", "on top of the {} boss"))
                if held
                else local.choice(("on the {} boss", "attach to the {} boss", "on the {} boss top"))
            )
            chunks.append((attach.format(relation), None, None))
        for role, v in dims.items():
            key = f"f{i}_{role}" if i else role
            if i:
                p[key] = v
                f[role] = key
            unit = f"{v / 10:g} cm" if local.random() < 0.25 else f"{v} mm"
            if role in ("x", "y"):
                axis = role.upper()
                label = ("local " if relation else "center ") + axis
                text = local.choice(
                    (
                        f"{label} {unit}",
                        f"{unit} along local {axis}" if relation else f"{axis} {unit}",
                    )
                )
            else:
                label = "recess depth" if role == "recess" else role
                text = local.choice((f"{label} {unit}", f"{unit} {label}"))
            chunks.append((text, role, key))
        local.shuffle(chunks)
        clauses.append(", ".join([local.choice(titles[kind]), *(s for s, _, _ in chunks)]))
        for _, role, key in chunks:
            if role:
                roles.append(role)
                bindings.append(key)
        if i:
            features.append(f)
        if kind == "boss":
            bosses.append(i)
    for parent in dict.fromkeys(b for b, _, _ in links):
        f = features[parent - 1]
        edits.extend({f[k]: p[f[k]] + 2} for k in ("x", "height"))
    for parent, i, field in links:
        key = features[i - 1]["y"]
        edits.append({key: p[key] + 1})
        if field != "order":
            # Reverse the comparison while preserving each child's original attachment.
            a = features[parent - 1][field]
            b = next(features[j - 1][field] for j in bosses if j != parent)
            patch = {a: p[b], b: p[a]}
            if patch not in edits:
                edits.append(patch)
    return dict(
        prompt=". ".join(clauses) + ".",
        request=dict(parameters=p, features=features, edits=edits),
        roles=roles,
        bindings=bindings,
    )


def data(split):
    """Yield independent training/validation designs or consecutive held-out pairs."""
    rng = random.Random("context-v1-" + split)
    held = split == "context"
    for i in range(COUNTS[split] // (2 if held else 1)):
        relation = RELATIONS[i % len(RELATIONS)]
        block = i // len(RELATIONS)
        longer = held and block >= 2
        n = 4 if longer else (2 + block % 2 if held else rng.choice((2, 3)))
        distract = held or rng.random() < 0.65
        second = (block in (1, 3)) if held else rng.random() < 0.45
        ops = _layout(rng, n, relation, distract, second)
        seed = rng.getrandbits(64)
        for j, layout in enumerate([ops, _contrast(ops, relation)] if held else [ops]):
            index = i * 2 + j if held else i
            yield dict(
                id=f"context_{split}_{index:04}",
                split=split,
                relation=relation,
                pair=f"context_pair_{i:03}" if held else None,
                group=("length" if longer else "wording") if held else split,
                **_render(seed, layout, held and not longer),
            )


def _audit_row(task):
    from .general import parse
    from .hybrid_native import require
    from .unified_eval import references
    from .unified_geometry import compile_graph

    row, solid = task
    request = row["request"]
    clauses = parse(row["prompt"])
    require(len(clauses) == 1 + len(request["features"]), "Clause count differs")
    values = [value for _, mentions in clauses for _, value in mentions]
    require(
        values == [request["parameters"][k] for k in row["bindings"]],
        "Bad unit or binding " + row["id"],
    )
    states = 1 + len(request["edits"])
    verified = 0
    if solid:
        verified = len(references(row))
        require(verified == states, "Missing states")
    else:
        compile_graph(request)
    return states, verified


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    import hashlib
    import json
    from pathlib import Path
    from .hybrid_data import worker

    parser = argparse.ArgumentParser(
        description="Check every graph and independently rebuild sampled solids."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--export", type=Path, help="Also save the three exact JSONL inputs.")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool:
        for split in COUNTS:
            rows = list(data(split))
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            if args.export:
                (args.export / (split + ".jsonl")).write_bytes(raw)
            checks = list(
                pool.map(
                    _audit_row,
                    ((r, split == "context" or i < 8) for i, r in enumerate(rows)),
                    chunksize=3,
                )
            )
            summary[split] = dict(
                sha256=hashlib.sha256(raw).hexdigest(),
                designs=len(rows),
                attachments=sum("parent" in f for r in rows for f in r["request"]["features"]),
                compiled_states=sum(n for n, _ in checks),
                solid_designs=sum(v > 0 for _, v in checks),
                matched_states=sum(v for _, v in checks),
            )
            print(split, summary[split], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
