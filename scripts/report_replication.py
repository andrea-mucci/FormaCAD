"""Recount all six locked fits and compare routing rules on identical edited drafts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from formacad.data import unsupported_shapes
from formacad.kernel.axial_program import require
from scripts import scope_geometry
from scripts.report_aperture import BINS, SMALL, ratio, table

SEEDS = {"P2": (6001, 6002, 6003), "T1": (6100, 6101, 6102)}
ALL = (*SEEDS["P2"], *SEEDS["T1"])
MODES = ("legacy", "supported", "guard")
PAIRS = (("legacy", "supported"), ("supported", "guard"), ("legacy", "guard"))
SCOPE = {"mouth": scope_geometry.FAMILIES, "near": unsupported_shapes.NEAR}
MAIN = ("test", *SCOPE)
SHIFT = ("ordinary", "correlated", "patch", "eroded", "tilt")
PANELS = (*MAIN, *SHIFT)
BASE = {
    "executable": "n",
    "raw_exact": "n",
    "continuous": "n",
    "exact": "n",
    "complete": "n",
    "small_exact": "small",
    "right": "openings",
}
# The same wrong count has two estimands. Keep the denominator explicit.
ROUTES = {
    "verified_complete": ("verified_complete", "complete"),
    "verified_risk": ("verified_wrong", "verified"),
    "coverage": ("returned", "n"),
    "typed": ("typed", "returned"),
    "risk": ("wrong", "returned"),
    "incidence": ("wrong", "n"),
}
HEADERS = (
    "Verified among complete",
    "Wrong / verified",
    "Returns / attempts",
    "Typed / returns",
    "Wrong / returns",
    "Wrong / attempts",
)


def _bit(x):
    require(type(x) in (bool, int) and x in (0, 1), "expected a binary grade")
    return int(x)


def _sizes(openings, counts):
    bins = openings["bins"]
    first = next((k for k in BINS if k in bins), "no cuts")
    require(set(bins) <= set(BINS) and first == openings["smallest"], "inconsistent bins")
    counts["small"] = int(first in ("<4", *SMALL))
    counts["small_exact"] = counts["small"] * counts["exact"]
    for key, item in bins.items():
        n, right = item["n"], item["final_right"]
        found = item.get("final_found", n)
        require(
            all(type(x) is int for x in (right, found, n)) and n > 0 and 0 <= right <= found <= n,
            "inconsistent reference counts",
        )
        if key in SMALL:
            counts.update(openings=n, right=right)
    return tuple(bins[k]["n"] if k in bins else 0 for k in BINS)


def _count(row):
    failure = row["failure"]
    c = Counter(n=1, failed=int(bool(failure)), interrupted=int(failure == "interrupted"))
    c["raw_failed"] = int(bool(row.get("raw_failure")))
    scope = row["panel"] in SCOPE
    for key in ("executable", "raw_exact", "continuous", "exact", "complete"):
        value = row[key]
        c[key] = 0 if value is None and (scope or failure) else _bit(value)
    require(c["raw_exact"] <= c["executable"] and c["complete"] <= c["exact"], "invalid draft")
    group = row["group"]
    if scope:
        require(group in SCOPE[row["panel"]], "unknown scope class")
        require(not c["complete"], "unsupported shape cannot be typed complete")
        signature = group
    else:
        signature = _sizes(row["openings"], c)
    v3 = row["geometry_v3"]
    require(
        v3 is not None or failure or not any(row["verified"].values()), "ungraded verified draft"
    )
    wrong = 1 - (_bit(v3) if v3 is not None else 0)
    for mode in MODES:
        verified = _bit(row["verified"][mode])
        returned = _bit(row["returned"][mode])
        require(returned <= verified and not (c["interrupted"] and verified), "invalid decision")
        c[mode + "_verified"] = verified
        c[mode + "_verified_complete"] = verified * c["complete"]
        c[mode + "_verified_wrong"] = verified * wrong
        c[mode + "_returned"] = returned
        c[mode + "_typed"] = returned * c["complete"]
        c[mode + "_wrong"] = returned * wrong
    require(
        c["guard_verified"] <= c["supported_verified"]
        and c["guard_returned"] <= c["supported_returned"],
        "guard accepted a rejected draft",
    )
    for before, after in PAIRS:
        for field in ("verified_complete", "verified_wrong", "returned", "wrong"):
            change = c[after + "_" + field] - c[before + "_" + field]
            if change:
                c[before, after, field, change] = 1
    return c, signature


def _interval(delta):
    """Keep the original estimate. Never condition a band on having returned something."""
    missing = int(np.isnan(delta[1:]).sum())
    return dict(
        estimate=None if np.isnan(delta[0]) else float(delta[0]),
        bounds=None if missing else np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        undefined=missing,
    )


def _paired(designs, draws, scope):
    """Sum the three seeds per family before drawing any design, then recompute ratios."""
    metrics = {k: (k, d) for k, d in BASE.items()}
    for mode in MODES:
        for name, (num, den) in ROUTES.items():
            metrics[mode + "_" + name] = (
                mode + "_" + num,
                den if den in ("n", "complete") else mode + "_" + den,
            )
    fields = sorted({key for pair in metrics.values() for key in pair})
    values = np.array([[[c[k] for k in fields] for c in pair] for pair in designs], dtype=np.int32)
    n = len(values)
    totals = np.empty((1 + draws, 2, len(fields)), dtype=np.int64)
    totals[0] = values.sum(axis=0)
    rng = np.random.default_rng(63)
    for start in range(1, draws + 1, 32):
        batch = totals[start : start + 32]
        indices = rng.integers(n, size=(len(batch), n))
        batch[:] = values[indices].sum(axis=1)
    counts = dict(zip(fields, totals.transpose(2, 1, 0), strict=True))
    rates = {}
    for key, (num, den) in metrics.items():
        result = np.full((2, draws + 1), np.nan)
        if not (scope and (key in BASE or key.endswith(("_typed", "_verified_complete")))):
            np.divide(counts[num], counts[den], out=result, where=counts[den] > 0)
        rates[key] = result
    family = {k: _interval(t1 - p2) for k, (p2, t1) in rates.items()}
    changes = {}
    for before, after in PAIRS:
        for key in ROUTES:
            delta = rates[after + "_" + key] - rates[before + "_" + key]
            for name, values in zip(SEEDS, delta, strict=True):
                changes[name, before, after, key] = _interval(values)
    return family, changes


def _panel(cases, size, draws):
    require(len(cases) == size * len(ALL), "incomplete six-seed panel")
    seeds = {s: Counter() for s in ALL}
    groups = {name: Counter() for name in SEEDS}
    classes = defaultdict(Counter)
    designs = []
    for index in range(size):
        signatures = {cases[index, seed][1] for seed in ALL}
        require(len(signatures) == 1, "misaligned reference designs")
        pair = []
        for name, members in SEEDS.items():
            counts = Counter()
            for seed in members:
                row, signature = cases[index, seed]
                seeds[seed].update(row)
                counts.update(row)
            if isinstance(signature, str):
                classes[signature, name].update(counts)
            groups[name].update(counts)
            pair.append(counts)
        designs.append(pair)
    delta, changes = _paired(designs, draws, bool(classes))
    return dict(seeds=seeds, groups=groups, classes=classes, delta=delta, changes=changes)


def summarize(rows, sizes, *, draws=5000):
    """Require the planned grid including explicit failure rows. Do not join by file order."""
    require(type(draws) is int and draws > 0, "invalid bootstrap size")
    require(
        set(sizes) == set(PANELS) and all(type(n) is int and n > 0 for n in sizes.values()),
        "invalid panel plan",
    )
    data = {name: {} for name in PANELS}
    for row in rows:
        name, index, seed = row["panel"], row["index"], row["seed"]
        require(
            name in data
            and type(index) is int
            and 0 <= index < sizes[name]
            and type(seed) is int
            and seed in ALL,
            "unexpected panel, design or seed",
        )
        require((index, seed) not in data[name], "duplicate design and seed")
        data[name][index, seed] = _count(row)
    return dict(draws=draws, panels={k: _panel(data[k], sizes[k], draws) for k in PANELS})


def _delta(stat):
    if stat["estimate"] is None:
        return "—"
    point = f"{100 * stat['estimate']:+.2f}"
    if stat["bounds"] is None:
        return f"{point} [{stat['undefined']} undefined]"
    low, high = stat["bounds"]
    return f"{point} [{100 * low:+.2f}, {100 * high:+.2f}]"


def _base(test):
    rows = []
    for family, members in SEEDS.items():
        counts = {seed: test["seeds"][seed] for seed in members}
        counts[family] = test["groups"][family]
        for label, c in counts.items():
            rows.append([label, *(ratio(c[k], c[d]) for k, d in BASE.items())])
    rows.append(["T1 − P2", *(_delta(test["delta"][k]) for k in BASE)])
    return table(
        [
            "Test",
            "Raw executable",
            "Raw exact",
            "Continuous complete",
            "Final exact",
            "Final complete",
            "Exact <8 px",
            "Type 4–8 px",
        ],
        rows,
    )


def _rates(c, mode, scope):
    for key, (num, den) in ROUTES.items():
        if scope and key in ("typed", "verified_complete"):
            yield "—"
        else:
            total = c[den] if den in ("n", "complete") else c[mode + "_" + den]
            yield ratio(c[mode + "_" + num], total)


def _shifts(panels):
    rows = []
    for name in SHIFT:
        p = panels[name]
        row = [name]
        for key in ("continuous", "complete"):
            row.extend(ratio(c[key], c["n"]) for c in p["groups"].values())
            row.append(_delta(p["delta"][key]))
        rows.append(row)
    return table(
        [
            "Capture",
            "P2 continuous",
            "T1 continuous",
            "Δ continuous",
            "P2 final",
            "T1 final",
            "Δ final",
        ],
        rows,
    )


def _reliability(panels):
    totals, differences = [], []
    for name, panel in panels.items():
        for mode in MODES if name in MAIN else ("guard",):
            for family, c in panel["groups"].items():
                totals.append([name, family, mode, *_rates(c, mode, name in SCOPE)])
            differences.append(
                [name, mode, *(_delta(panel["delta"][mode + "_" + key]) for key in ROUTES)]
            )
    return [
        *table(["Panel", "Group", "Rule", *HEADERS], totals),
        "Paired T1 − P2 differences in percentage points.",
        "",
        *table(["Panel", "Rule", *HEADERS], differences),
    ]


def _transitions(panels):
    headers = ("Verified complete", "Wrong verified", "Returns", "Wrong returns")
    rows = []
    for name in MAIN:
        panel = panels[name]
        for family, c in panel["groups"].items():
            for a, b in PAIRS:
                transitions = [
                    f"{c[a, b, key, 1]}/{c[a, b, key, -1]}"
                    for key in ("verified_complete", "verified_wrong", "returned", "wrong")
                ]
                deltas = [_delta(panel["changes"][family, a, b, key]) for key in ROUTES]
                if name in SCOPE:
                    transitions[0] = "—"
                rows.append([name, family, f"{a} → {b}", *transitions, *deltas])
    return table(["Panel", "Group", "Rule", *headers, *("Δ " + k for k in HEADERS)], rows)


def _guard(panels):
    def counts(c):
        return f"{c['guard_wrong']}/{c['guard_returned']}/{c['n']}"

    rows = []
    for seed in ALL:
        c = panels["test"]["seeds"][seed]
        rows.append(
            [seed, *_rates(c, "guard", False), *(counts(panels[k]["seeds"][seed]) for k in SCOPE)]
        )
    classes = [
        [name, group, *(counts(panels[name]["classes"][group, family]) for family in SEEDS)]
        for name, labels in SCOPE.items()
        for group in labels
        if (group, "P2") in panels[name]["classes"]
    ]
    return [
        *table(["Seed", *HEADERS, *SCOPE], rows),
        *table(["Panel", "Class", *SEEDS], classes),
    ]


def markdown(summary):
    panels = summary["panels"]

    def errors(c):
        return f"{c['raw_failed']}/{c['failed']}/{c['interrupted']}/{c['n']}"

    failures = [[k, *map(errors, p["seeds"].values())] for k, p in panels.items()]
    return "\n".join(
        [
            "### Paired reconstruction",
            "",
            f"Intervals use {summary['draws']:,} paired design bootstrap draws per panel, seed 63. "
            "Each draw keeps all six fits and all rules together and recomputes pooled ratios. "
            "95% percentile intervals cover design sampling with fixed seeds. They are pointwise. "
            "A dash marks an unavailable rate. Any zero denominator among draws suppresses the band. "
            "A constant bootstrap result cannot exclude rare events.",
            "",
            "Differences are percentage points. Size uses the smallest reference opening for exactness "
            "and all reference openings in [4, 8) px for type, including missed locations.",
            "",
            *_base(panels["test"]),
            "The same designs recur across shifts. Completion differences are T1 − P2.",
            "",
            *_shifts(panels),
            "### Return reliability",
            "",
            "Wrong means failed sampled v3. Typed means final complete. Scope has no typed reference. "
            "Every attempt counts toward coverage and wrong returns per attempt.",
            "",
            *_reliability(panels),
            "### Same-draft comparisons",
            "",
            "The first four count columns give additions / removals on identical fitted drafts. "
            "Differences are second minus first in percentage points.",
            "",
            *_transitions(panels),
            "### Guard by seed and unsupported class",
            "",
            "Test rates precede the scope columns. Each scope cell gives wrong / returns / attempts.",
            "",
            *_guard(panels),
            "Raw grading errors / failed fits or inference / interrupted subset / attempts. "
            "The first two counts can overlap.",
            "",
            *table(["Panel", *ALL], failures),
        ]
    )


def render(root):
    from scripts import replication_panel, replication_study

    return markdown(summarize(replication_study.rows(root), replication_panel.SIZE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(render(parser.parse_args().root))
