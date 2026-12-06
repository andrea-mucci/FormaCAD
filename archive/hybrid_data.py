"""Seeded compositional CAD requests, explicit measurement slots and independent shape checks."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import re
import time

from .fixtures import write_json, write_rows

UNITS = {
    "mm": Decimal(1),
    "cm": Decimal(10),
    "in": Decimal("25.4"),
    "inch": Decimal("25.4"),
    "inches": Decimal("25.4"),
}
MEASURE = re.compile(r"(?<![\w.+@/-])([0-9]+(?:\.[0-9]+)?)\s*(mm|cm|inches|inch|in)\b", re.I)
ZONES = (
    ("plate", "disk"),
    ("", "bore", "square", "boss", "pocket"),
    ("", "xholes", "yholes", "xposts", "yposts"),
    ("", "corners", "studs"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize(prompt):
    """Read explicit positive measures only. Never ask the model to spell a number."""
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 1500 or "@" in prompt:
        raise ValueError("expected a short request without slot markers")
    values = []

    def slot(m):
        number = Decimal(m[1]) * UNITS[m[2].lower()]
        if not Decimal("0.1") <= number <= 1000 or Decimal(str(float(number))) != number:
            raise ValueError("measurement outside supported range or precision")
        values.append(float(number))
        return " @" + str(len(values) - 1) + " "

    if re.search(r"[-+]\s*[0-9]", prompt):
        raise ValueError("signed dimensions unsupported")
    text = MEASURE.sub(slot, prompt.lower())
    if not 1 <= len(values) <= 9 or re.search(r"[^a-z\s.,;:()-]", re.sub(r"@[0-8]", "", text)):
        raise ValueError("use explicit decimal mm, cm or in for every measurement")
    return " ".join(re.findall(r"@[0-8]|[a-z]+", text)), values


def measurement(value):
    if not MEASURE.fullmatch(value.strip()):
        raise ValueError("expected one measurement with units")
    return normalize(value)[1][0]


def families(seed=73):
    kinds = [tuple(k for k in f if k) for f in product(*ZONES) if any(f[1:])]
    # Freeze whole operation combinations independently of dimensions and wording.
    kinds.sort(key=lambda f: digest((str(seed) + "/" + "/".join(f)).encode()))
    return [
        (f, "test" if i < 24 else "validation" if i < 36 else "train") for i, f in enumerate(kinds)
    ]


def render(ops, rng, wording):
    # Numeric identifiers below are internal keys. Only the unit-bearing text reaches inference.
    dimensions = {}
    args = {}
    names = {}
    clauses = []
    stock = ops[0]
    for op in ops:
        args[op] = []

        def field(name, x, share=False):
            if share and names and rng.random() < 0.33:
                source = rng.choice(list(names))
                args[op].append(names[source])
                return "the same diameter as the " + source
            key = "v" + str(len(dimensions))
            dimensions[key] = x
            args[op].append(key)
            return "{" + key + "}"

        if op in ("plate", "disk"):
            w = field("width", rng.randrange(720, 1401) / 10)
            d = field("depth", rng.randrange(680, 1201) / 10) if op == "plate" else None
            h = field("height", rng.randrange(90, 241) / 10)
            if op == "plate":
                clause = rng.choice(
                    [
                        f"Start with a rectangular plate {w} wide, {d} deep and {h} thick",
                        f"Make a plate of width {w}, depth {d}, thickness {h}",
                        f"Use a {h} thick rectangular plate, width {w} and depth {d}",
                    ]
                )
                if wording:
                    clause = f"Use a rectangular plate with depth {d}, width {w} and thickness {h}"
            else:
                clause = rng.choice(
                    [
                        f"Start with a disk of diameter {w} and thickness {h}",
                        f"Make a round disk {w} across and {h} thick",
                        f"Use a {h} thick disk of diameter {w}",
                    ]
                )
                if wording:
                    clause = f"Make the disk thickness {h} and its diameter {w}"
            clauses.append(clause)
            continue
        diameter = field("size", rng.randrange(32, 111) / 10, op != "square")
        if op in ("boss", "pocket", "xposts", "yposts", "studs"):
            z = field("vertical", rng.randrange(20, 71) / 10)
        if op in ("bore", "square", "boss", "pocket"):
            if op != "square":
                names["center feature"] = args[op][0]
            clause = {
                "bore": f"Drill a central through hole of diameter {diameter}",
                "square": f"Cut a centered square through opening of side {diameter}",
                "boss": f"Add a central round boss of diameter {diameter} and height HEIGHT",
                "pocket": f"Cut a central blind round pocket of diameter {diameter} and depth HEIGHT",
            }[op]
            if op in ("boss", "pocket"):
                clause = clause.replace("HEIGHT", z)
            if wording:
                clause = (
                    clause.replace("central", "centered")
                    .replace(" of diameter", " with diameter")
                    .replace(" of side", " with side")
                )
            elif rng.random() < 0.5:
                clause = clause.replace("central", "centered").replace("Drill", "Cut")
        else:
            axis = op[0] in "xy"
            if axis:
                loc = f"at plus and minus a quarter of the {'width' if op[0] == 'x' else 'depth'} on the {op[0].upper()} axis"
                names["axis pair"] = args[op][0]
            else:
                loc = "at all four combinations of quarter width and quarter depth offsets"
            action = (
                "Drill through holes"
                if op in ("xholes", "yholes", "corners")
                else "Add round posts"
            )
            size = "with diameter " + diameter
            if op in ("xposts", "yposts", "studs"):
                size += " and height " + z
            if wording:
                clause = f"{loc.capitalize()}, {action.lower()} {size}"
            elif rng.random() < 0.5:
                clause = f"{action} {loc} {size}"
            else:
                clause = f"{action} {size} {loc}"
        clauses.append(clause)
    template = (". ".join(clauses) + ".").replace(
        "with diameter the same diameter", "with the same diameter"
    )
    keys = re.findall(r"\{(v\d+)\}", template)
    units = {}
    for k in keys:
        value = Decimal(str(dimensions[k]))
        if rng.random() < 0.12 and int(k[1:]) >= (3 if stock == "plate" else 2):
            value = Decimal(rng.randrange(10, 29)) / 100
            units[k] = f"{value} in"
        elif rng.random() < 0.28:
            units[k] = f"{value / 10} cm"
        else:
            units[k] = f"{value} mm"
    prompt = template.format(**units)
    text, values = normalize(prompt)
    tokens = [x for op in ops for x in [op, *["@" + str(keys.index(k)) for k in args[op]]]]
    return prompt, text, values, tokens


def samples(seed=73):
    rng = random.Random(seed)
    stocks = set()
    for i, (ops, cohort) in enumerate(families(seed)):
        for j in range(18):
            split = cohort
            if split == "train" and j >= 14:
                split = "dimensions" if j < 16 else "wording"
            while True:
                prompt, text, values, tokens = render(ops, rng, split == "wording")
                n = 3 if ops[0] == "plate" else 2
                stock = (ops[0], *(values[int(k[1:])] for k in tokens[1 : n + 1]))
                if stock not in stocks:
                    break
            stocks.add(stock)
            # Change one feature dimension, deliberately exercising shared references.
            refs = Counter(x for x in tokens[n + 1 :] if x.startswith("@"))
            k = int(max(refs, key=refs.get)[1:])
            v = float(Decimal(str(values[k])) + Decimal("0.35"))
            yield dict(
                id=f"p{i * 18 + j:05d}",
                split=split,
                family="/".join(ops),
                prompt=prompt,
                text=text,
                values=values,
                tokens=tokens,
                edits=[{f"p{k}": v}],
                edit_request=f"Set @{k} to {v} mm",
                source="project-authored hybrid generator",
                training_approved=False,
            )


def worker():
    from OCP.OSD import OSD_Parallel, OSD_ThreadPool

    OSD_Parallel.SetUseOcctThreads_s(True)
    OSD_ThreadPool.DefaultPool_s().Init(1)


def check(task):
    from .hybrid_geometry import compile_graph, oracle
    from .design import build, compare_shapes

    root, row = task
    dest = root / "refs" / row["id"]
    dest.mkdir(parents=True)
    graph = compile_graph(row["tokens"], row["values"])
    hashes = []
    checks = []
    nominal = None
    for name, edit in zip(("nominal", "edit-0"), [{}, *row["edits"]], strict=True):
        values = [edit.get(f"p{i}", v) for i, v in enumerate(row["values"])]
        actual, _ = build(graph, edit or None)
        expected = oracle(row["tokens"], values)
        result = compare_shapes(expected, actual)
        if not result["ok"]:
            raise ValueError((row["id"], name, result["error"]))
        if nominal is None:
            nominal = actual
        elif (
            abs(actual.Volume() - checks[0]["volume"]) < 1e-6
            and compare_shapes(nominal, actual)["status"] != "fail"
        ):
            raise ValueError("ineffective or inconclusive edit")
        path = dest / (name + ".brep")
        actual.exportBrep(str(path))
        hashes.append(digest(path.read_bytes()))
        checks.append(dict(volume=actual.Volume(), difference=result["relative_difference"]))
    return dict(**row, graph=graph, brep_sha256=hashes, checks=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=5, choices=range(1, 13))
    p.add_argument("--preview", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=a.resume)
    rows = list(samples())
    if len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("duplicate request")
    done = 0
    if a.resume:
        from .hybrid_geometry import compile_graph

        if list(map(json.loads, (root / "requests.jsonl").read_text().splitlines())) != rows:
            raise ValueError("requests changed")
        for line in (root / "checked.jsonl").read_text().splitlines():
            record = json.loads(line)
            row = rows[done]
            if any(record[k] != v for k, v in row.items()) or record["graph"] != compile_graph(
                row["tokens"], row["values"]
            ):
                raise ValueError("changed record")
            folder = root / "refs" / row["id"]
            if record["brep_sha256"] != [
                digest((folder / f).read_bytes()) for f in ("nominal.brep", "edit-0.brep")
            ]:
                raise ValueError("changed references")
            done += 1
        for row in rows[done:]:
            folder = root / "refs" / row["id"]
            if folder.exists():
                folder.rename(folder.with_name(folder.name + f".partial-{time.time_ns()}"))
    else:
        write_rows(root / "requests.jsonl", rows)
    if a.preview:
        return
    start = time.monotonic()
    with (
        ProcessPoolExecutor(a.jobs, initializer=worker) as pool,
        (root / "checked.jsonl").open("a" if a.resume else "w") as out,
    ):
        for i, row in enumerate(pool.map(check, ((root, r) for r in rows[done:])), done + 1):
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=out, flush=True)
            if i % 100 == 0:
                print(i, flush=True)
    write_json(
        root / "summary.json",
        dict(
            rows=len(rows),
            families=len(families()),
            splits=dict(Counter(r["split"] for r in rows)),
            checks=2 * len(rows),
            resumed_rows=done,
            seconds_this_invocation=time.monotonic() - start,
            requests_sha256=digest((root / "requests.jsonl").read_bytes()),
            checked_sha256=digest((root / "checked.jsonl").read_bytes()),
        ),
    )


if __name__ == "__main__":
    main()
