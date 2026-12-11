"""Aggregate only. Never print paths, individual designs, hashes or weights."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from scripts import robust_study as study, resolution_oracle

read = study.common.read_unique
require = study.require


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---"] * len(header)) + " |")
    for row in rows:
        require(len(row) == len(header), "ragged report")
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.2f}%)" if b else "0/0 (undefined)"


def marks(value):
    if isinstance(value, list):
        return "/".join(map(marks, value))
    return "pass" if value else "miss"


def results(root):
    selected = read(root / "selection.json")
    labels = list(selected["models"])
    require(len(labels) == 3, "need three seeds")
    scores = {}
    types = {}
    for label in labels:
        folder = root / "scores" / label
        merged = defaultdict(dict)
        for split in study.CONFIRM:
            for stage, groups in study.verified_summary(root, label, split)["counts"].items():
                require(not merged[stage].keys() & groups.keys(), "overlapping panels")
                merged[stage].update(groups)
        scores[label] = merged
        bins = defaultdict(Counter)
        for i in range(2000):
            row = read(folder / "fit" / f"test-{i:04d}.json")
            for stage in ("raw", "continuous", "final"):
                for name, values in row[stage]["types"].items():
                    bins[stage, name].update(values)
        types[label] = bins
    print("## Confirmation decisions\n")
    rows = []
    for label, s in scores.items():
        raw, base, final = s["raw"], s["continuous"], s["final"]
        tests = study.targets(raw["test"], final, base, raw["train"])
        require(
            all(types[label][stage, "step/<8"]["n"] for stage in ("raw", "continuous", "final")),
            "missing K7",
        )
        rows.append([label, *map(marks, tests.values()), "reported"])
    table(["Model", "K1", "K2", "K3", "K4", "K5", "K6", "K7"], rows)
    print(
        "K2 lists return fraction, typed completeness and v3 among returns. K3 follows the four scope panels in generation order. K5 lists correlated noise and patches. K7 requires disclosure.\n"
    )
    rows = []
    for label, s in scores.items():
        t = s["raw"]["test"]
        train = s["raw"]["train"]
        rows.append(
            [
                label,
                pct(t["executable"], 2000),
                pct(t["exact"], 2000),
                pct(train["exact"], 1000),
                f"{abs(train['exact'] * 0.1 - t['exact'] * 0.05):.2f}",
            ]
        )
    table(
        ["Raw network with legal clamps", "Executable", "Exact", "Rescan exact", "Gap (points)"],
        rows,
    )
    rows = []
    for label, s in scores.items():
        for stage in ("continuous", "final"):
            t = s[stage]["test"]
            rows.append(
                [
                    label,
                    stage,
                    pct(t["exact"], 2000),
                    pct(t["complete"], 2000),
                    pct(t["returned"], 2000),
                    pct(t["returned_complete"], t["returned"]),
                    pct(t["returned_geometry_v3"], t["returned"]),
                    t["questions"],
                    2000 - t["returned"] - t["questions"],
                ]
            )
    table(
        [
            "After solver",
            "Draft",
            "Exact",
            "Complete",
            "Return",
            "Complete given return",
            "v3 given return",
            "Ask",
            "Refuse",
        ],
        rows,
    )
    print(
        "## Generalization\n\nCells show complete counts for unchanged fit → gated edits. The six capture conditions use paired designs.\n"
    )
    groups = [
        "held",
        *sorted(k for k in scores[labels[0]]["continuous"] if k.startswith("held/")),
        *study.panel.SHIFTS,
    ]
    table(
        ["After solver", "Attempts", *labels],
        [
            [
                group,
                scores[labels[0]]["continuous"][group]["n"],
                *[
                    f"{s['continuous'][group]['complete']} → {s['final'][group]['complete']}"
                    for s in scores.values()
                ],
            ]
            for group in groups
        ],
    )
    print(
        "## Unsupported shapes\n\nCounts are returns / wrong by v3. Each cell gives unchanged fit and gated edits with the selected policy, followed by forced local check off → on for each of those same drafts. All wrong-return limits divide by attempts.\n"
    )

    def scope(s, key):
        def pair(t, k):
            return f"{t[k]}/{t['wrong' if k == 'returned' else k + '_wrong']}"

        def both(k):
            return " · ".join(pair(s[stage][key], k) for stage in ("continuous", "final"))

        return both("returned") + " (" + both("without_local") + " → " + both("with_local") + ")"

    groups = []
    for p in ("extra", "novel", "scope", "new"):
        groups.extend(
            [p, *sorted(k for k in scores[labels[0]]["continuous"] if k.startswith(p + "/"))]
        )
    table(
        ["Panel", "Attempts", *labels],
        [
            [k, scores[labels[0]]["continuous"][k]["n"], *[scope(s, k) for s in scores.values()]]
            for k in groups
        ],
    )
    print(
        "## Type by opening span at 128 pixels\n\nThe supplied-pose and supplied-dimension oracle compares only two sibling types on separate controls. It measures available evidence under those assumptions. Each oracle cell gives wins and wins over 20% margin per attempted operation. Learned cells give correct type / all reference cuts, then correct sibling / matched same-family cuts. The three entries follow raw network, unchanged fit and gated edits. Patterns count once.\n"
    )
    oracle = resolution_oracle.verified(root / "resolution")["bins"]

    def ceiling(k, r):
        if k not in oracle:
            return "—"
        t = oracle[k]
        return f"{t.get(r, 0)}, {t.get(r + '_strong', 0)} / {t['n']}"

    def learned(label, k):
        items = []
        for stage in ("raw", "continuous", "final"):
            t = types[label][stage, k]
            items.append(
                f"{t['right']}/{t['n']}"
                + (f" ({t['sibling_right']}/{t['sibling']})" if t["sibling"] else "")
            )
        return " → ".join(items)

    keys = sorted(
        {k for _, k in types[labels[0]]} | set(oracle),
        key=lambda k: (k.rsplit("/", 1)[0], study.resolution.BINS.index(k.rsplit("/", 1)[1])),
    )
    table(
        ["Type / pixels", "Oracle 128", "Oracle 256", *labels],
        [
            [k, ceiling(k, "128"), ceiling(k, "256"), *[learned(label, k) for label in labels]]
            for k in keys
        ],
    )
    print(
        "Mean absolute shoulder error in mm on matched stepped pairs, including sibling mistakes. Each cell gives error and denominator.\n"
    )

    def shoulder(t):
        n = t["shoulder_n"]
        return f"{t['shoulder_abs_mm'] / n:.3f} ({n})" if n else "—"

    table(
        ["Model", "Pixels", "Raw network", "After solver, unchanged", "After solver, gated"],
        [
            [
                label,
                b,
                *[shoulder(types[label][s, "step/" + b]) for s in ("raw", "continuous", "final")],
            ]
            for label in labels
            for b in study.resolution.BINS
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    results(parser.parse_args().root)
