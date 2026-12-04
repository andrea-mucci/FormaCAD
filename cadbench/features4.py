"""Explicit rectangular sketch cuts and fixed-count editable patterns."""

from copy import deepcopy
import re
from . import gen, gen3
from .hybrid_native import require
from .unified_geometry import compile_graph

MEASURE = rf"({gen3.NUM})\s*(mm|cm|in)\b"
RECT = re.compile(
    r"(?:(?:cut|add|sketch|make) (?:a )?)?rectangular (?:sketch |through )?(?:opening|cutout|cut|window)\b",
    re.I,
)
START = re.compile(r"(?:pattern|repeat|array)\s+(?:feature|operation)\s*#?(\d+)\s+", re.I)


def mm(n, u):
    return float(n) * {"mm": 1, "cm": 10, "in": 25.4}[u.lower()]


def fields(text, required):
    values = {}
    for item in text.strip(" ,").split(","):
        m = re.fullmatch(rf"\s*(?:center )?([a-z]+)\s*[:=]?\s*{MEASURE}\s*", item, re.I)
        require(
            m and m[1].lower() not in values,
            "Use distinct, comma-separated labelled dimensions with units.",
        )
        values[m[1].lower()] = mm(m[2], m[3])
    require(set(values) == set(required), "Specify " + ", ".join(required) + ".")
    return values


def pattern(text):
    m = START.match(text)
    require(m, "Use ‘Repeat feature 1 along X, 3 instances, pitch 20 mm’.")
    tail = text[m.end() :]
    line = re.fullmatch(
        rf"along ([xy]),?\s*(\d+) (?:instances|positions|total),?\s*pitch {MEASURE}", tail, re.I
    )
    if line:
        axis = line[1].lower()
        counts = {"x": 1, "y": 1, axis: int(line[2])}
        pitch = {axis: mm(line[3], line[4])}
    else:
        grid = re.fullmatch(
            rf"in (\d+) columns and (\d+) rows,?\s*(?:with )?x pitch {MEASURE}(?:,| and)\s*y pitch {MEASURE}",
            tail,
            re.I,
        )
        require(grid, "Specify columns, rows and both signed pitches. Counts include the seed.")
        counts = dict(x=int(grid[1]), y=int(grid[2]))
        require(min(counts.values()) >= 2, "Use a linear pattern for a single row or column.")
        pitch = dict(x=mm(grid[3], grid[4]), y=mm(grid[5], grid[6]))
    require(
        min(counts.values()) >= 1 and 2 <= counts["x"] * counts["y"] <= 16 and all(pitch.values()),
        "Use 2–16 positions including the seed and nonzero pitch.",
    )
    return dict(index=int(m[1]), counts=counts, pitch=pitch)


def split(prompt):
    parts = [s.strip() for s in gen.SENTENCE.split(prompt.strip().removesuffix("."))]
    spec = {}
    if START.match(parts[-1]):
        spec["pattern"] = pattern(parts.pop())
    if parts and (m := RECT.match(parts[-1])):
        spec["rectangle"] = fields(parts.pop()[m.end() :], ["x", "y", "length", "width"])
    require(
        parts and not any(START.match(s) or RECT.match(s) for s in parts),
        "Put one rectangular cut and one optional pattern after the plate, features and links.",
    )
    return (". ".join(parts) + "." if spec else prompt), spec


def stock(text):
    s = gen3.normalize(text).strip().removesuffix(".")
    m = re.fullmatch(r"(?:plate|base plate)\s+(.+)", s, re.I)
    require(m, "Supply a plate and its width, depth and thickness.")
    p = fields(m[1], ["width", "depth", "thickness"])
    return dict(
        route="stock",
        stock_text=text,
        request=dict(parameters=p, features=[], edits=[]),
        bindings=[dict(parameter=k, field=k, source=text) for k in p],
        questions=[],
        warnings=[],
    )


def apply(proposal, spec):
    if not spec:
        return proposal
    a = deepcopy(proposal)
    a["feature_spec"] = deepcopy(spec)
    r = a["request"]
    fs, p = r["features"], r["parameters"]

    def parameter(k, v):
        require(k not in p and k not in r.get("relations", {}), "Duplicate feature dimension.")
        p[k] = v
        a["bindings"].append(dict(parameter=k, field=k, source=f"{v:g} mm"))
        return k

    if "rectangle" in spec:
        fields = {k: parameter(f"f{len(fs) + 1}_{k}", v) for k, v in spec["rectangle"].items()}
        fs.append(dict(kind="rectangle", mirror="none", x_from="center", y_from="center", **fields))
        a["questions"].append(
            "Is the rectangular through sketch centered at the specified X and Y, with length along X and width along Y?"
        )
    if "pattern" in spec:
        pat = spec["pattern"]
        i = pat["index"]
        require(1 <= i <= len(fs), "Name an existing seed feature.")
        seed = fs[i - 1]
        require(
            seed["mirror"] == "none"
            and "parent" not in seed
            and not any(f.get("parent") == i for f in fs),
            "Pattern a single unattached feature without children.",
        )
        require(
            seed["x_from"] == seed["y_from"] == "center",
            "Use center coordinates for the pattern seed.",
        )
        pitches = {k: parameter("pitch_" + k, v) for k, v in pat["pitch"].items()}
        links = r.setdefault("relations", {})
        for y in range(pat["counts"]["y"]):
            for x in range(pat["counts"]["x"]):
                if not (x or y):
                    continue
                copy = seed.copy()
                for axis, n in [("x", x), ("y", y)]:
                    if not n:
                        continue
                    name = f"f{len(fs) + 1}_{axis}"
                    require(name not in links and name not in p, "Pattern name conflict.")
                    origin = seed[axis]
                    step = dict(source=pitches[axis], scale=n)
                    if origin == 0:
                        links[name] = dict(**step, offset=0)
                    else:
                        links[name] = dict(
                            terms=[
                                dict(
                                    source=origin.lstrip("-"),
                                    scale=-1 if origin.startswith("-") else 1,
                                ),
                                step,
                            ],
                            offset=0,
                        )
                    copy[axis] = name
                fs.append(copy)
        a["questions"].append(
            f"Repeat feature {i} in {pat['counts']['x']} columns and {pat['counts']['y']} rows including the original? Counts are fixed. Sizes and pitch remain editable."
        )
    compile_graph(r)
    return a
