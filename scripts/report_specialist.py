"""Re-tally the locked Gen-62 confirmation as aggregate Markdown."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from formacad.data import programs, unsupported_shapes
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist
from scripts import check_readability as common, specialist_panel as panel
from scripts.report_aperture import BINS, SMALL, flag, ratio, table

FAMILIES = ("through", "flat/point", "step", "slot", "pocket")
EXPOSURE = ("exposed", "held-out")


def collect(rows, train=None):
    """Count failed attempts, including labelled operations with no decoded match."""
    groups = defaultdict(Counter)
    designs = defaultdict(Counter)
    openings = defaultdict(Counter)
    classes = defaultdict(Counter)
    probes = []
    for row in rows:
        name, group = row["panel"], row["group"]
        raw, continuous, final = row["raw"], row["continuous"], row["final"]
        verified = bool(final["verified"])
        returned = final["decision"] == "return"
        require(
            final["decision"] in ("ask", "return", "refuse")
            and (not returned or (verified and final["geometry_v3"] in (0, 1))),
            "invalid confirmation decision",
        )
        failure = row["failure"]
        require(failure != "interrupted" or not returned, "interrupted return")
        counts = dict(
            n=1,
            failed=int(bool(failure)),
            interrupted=int(failure == "interrupted"),
            executable=raw["executable"],
            raw=raw["exact"],
            continuous=continuous["complete"],
            exact=final["exact"],
            complete=final["complete"],
            verified_complete=int(verified and final["complete"]),
            returned=int(returned),
            typed=int(returned and final["complete"]),
            wrong=int(returned and not final["geometry_v3"]),
        )
        groups[name].update(counts)
        if name == "held":
            require(group in programs.HOLDOUTS, "unexpected held group")
            groups[group].update(counts)
        if name in panel.SCOPE:
            require(bool(group), "missing scope class")
            exposure = "exposed" if unsupported_shapes.exposed(group) else "held-out"
            groups[exposure].update(counts)
            classes[name, exposure, group].update(counts)
        if name != "test":
            continue
        sizes = row["openings"]
        smallest = next((k for k in BINS if k in sizes["bins"]), "no cuts")
        require(
            sizes["smallest"] == smallest
            and set(sizes["bins"]) <= set(BINS)
            and set(row["families"]) <= set(FAMILIES),
            "invalid test bins",
        )
        designs[smallest].update(counts)
        for size, values in sizes["bins"].items():
            openings[size].update(
                n=values["n"], found=values["final_found"], right=values["final_right"]
            )
        for family, values in row["families"].items():
            openings[family].update(values)
        probes.extend(row["probe"])
    for key in ("n", "found", "right"):
        require(
            sum(openings[k][key] for k in BINS) == sum(openings[k][key] for k in FAMILIES),
            "family and size tallies disagree",
        )
    if train is not None:
        groups["train"].update(train)
    expected = ("test",) if train is None else (*panel.GROUPS["test"], *panel.SHIFT, "train")
    for name in expected:
        require(groups[name]["n"] == panel.SIZE[name], "incomplete confirmation")
    return dict(
        groups=groups,
        designs=designs,
        openings=openings,
        classes=classes,
        probe=opening_specialist.summarize(probes),
    )


def _target(n, total, percent):
    return f"{ratio(n, total)} {flag(total > 0 and 100 * n >= percent * total)}"


def _targets(result):
    groups = result["groups"]
    main = groups["test"]
    returns = main["returned"]
    designs = sum((result["designs"][k] for k in ("<4", *SMALL)), Counter())
    openings = sum((result["openings"][k] for k in SMALL), Counter())
    values = {
        "M1 final complete ≥55%": _target(main["complete"], main["n"], 55),
        "M2 returned ≥32%": _target(returns, main["n"], 32),
        "M2 typed among returns ≥85%": _target(main["typed"], returns, 85),
        "M2 v3 among returns ≥97%": _target(returns - main["wrong"], returns, 97),
        "M4 exact below 8 px ≥50%": _target(designs["exact"], designs["n"], 50),
        "M4 right type at 4–8 px ≥72%": _target(openings["right"], openings["n"], 72),
        "M5 verified among complete ≥80%": _target(main["verified_complete"], main["complete"], 80),
        "M6 raw executable ≥98%": _target(main["executable"], main["n"], 98),
    }
    for condition in ("correlated", "patch"):
        values[f"M6 {condition} / ordinary ≥75%"] = (
            _target(groups[condition]["continuous"], groups["ordinary"]["continuous"], 75)
            if "train" in groups
            else "—"
        )
    return values


def _captures(results):
    def cell(data, name):
        if name not in data["groups"]:
            return "—"
        c = data["groups"][name]
        fitted = "—" if name == "train" else f"{c['continuous']}/{c['complete']}"
        return f"{c['raw']} · {fitted} · {c['failed']}/{c['interrupted']} · {c['n']}"

    names = ("test", "train", "held", *programs.HOLDOUTS, *panel.SHIFT)
    return table(
        ["Capture", *results],
        [[k, *(cell(data, k) for data in results.values())] for k in names],
    )


def _scope(results):
    full = {k: v for k, v in results.items() if "train" in v["groups"]}
    first = next(iter(full.values()))

    def cell(data, name):
        c = data["groups"][name]
        score = ratio(c["wrong"], c["n"])
        if name in panel.SCOPE:
            score += " " + flag(50 * c["wrong"] <= c["n"])
        return f"{score} · {c['returned']} · {c['failed']}/{c['interrupted']}"

    lines = table(
        ["Scope", *full],
        [[k, *(cell(data, k) for data in full.values())] for k in (*panel.SCOPE, *EXPOSURE)],
    )
    lines.extend(
        ["Wrong returns by class follow the order shown. Parentheses give attempts per class.", ""]
    )
    rows = []
    for name in panel.SCOPE:
        for exposure in EXPOSURE:
            keys = sorted(k for k in first["classes"] if k[:2] == (name, exposure))
            if not keys:
                continue
            counts = {first["classes"][k]["n"] for k in keys}
            require(len(counts) == 1, "uneven scope classes")
            n = counts.pop()
            require(
                all(data["classes"][k]["n"] == n for k in keys for data in full.values()),
                "scope classes differ between seeds",
            )
            label = f"{name}, {exposure} ({n}) · " + ", ".join(k[2] for k in keys)
            rows.append(
                [
                    label,
                    *(
                        ", ".join(str(data["classes"][k]["wrong"]) for k in keys)
                        for data in full.values()
                    ),
                ]
            )
    return lines + table(["Classes", *full], rows)


def _openings(results):
    def designs(data, key):
        d = data["designs"][key]
        return f"{d['exact']}/{d['complete']}/{d['n']}"

    def cuts(data, key):
        c = data["openings"][key]
        group = "all/" + key if key in BINS else key + "/all"
        b = data["probe"]["bins"].get(group, Counter())
        return f"{c['found']}/{c['right']}/{c['n']} · {b['network']}/{b['specialist']}/{b['n']}"

    lines = table(
        ["Smallest mouth (px)", *results],
        [[k, *(designs(d, k) for d in results.values())] for k in (*BINS, "no cuts")],
    )
    lines.extend(
        [
            "Each operation counts once, including patterns. Cells give final found / right type / "
            "all reference openings, then network right / specialist right / matched continuous openings.",
            "",
        ]
    )
    lines.extend(
        table(
            ["Mouth (px) or family", *results],
            [[k, *(cuts(d, k) for d in results.values())] for k in (*BINS, *FAMILIES)],
        )
    )
    order = opening_specialist.CLASSES
    lines.extend(
        [
            "Specialist confusion on matched continuous openings. Rows give the reference kind. "
            "Within each cell the predicted counts follow this order — " + ", ".join(order) + ".",
            "",
        ]
    )
    return lines + table(
        ["True kind", *results],
        [
            [
                name,
                *(
                    " ".join(map(str, d["probe"]["confusion"]["specialist"][i]))
                    for d in results.values()
                ),
            ]
            for i, name in enumerate(order)
        ],
    )


def markdown(results):
    targets = [_targets(result) for result in results.values()]
    lines = [
        "## Confirmation",
        "",
        "M1, M2, M4 and M5 use final drafts after fitting and edits. The shift ratios use "
        "continuous completion before edits on 300 paired designs. Dashes mark unplanned evaluations.",
        "",
        *table(["Target", *results], [[k, *(t[k] for t in targets)] for k in targets[0]]),
        "Cells show raw exact, continuous / final complete, failures / interrupted subset, "
        "and attempts. The five held groups partition the held total. Training re-scans use raw predictions.",
        "",
        *_captures(results),
        "### M3 · Wrong unconditional returns by v3",
        "",
        "Cells show wrong / attempts (target ≤2% per panel), all returns, and failures / "
        "interrupted subset. Exposed and held-out totals pool classes across the six panels.",
        "",
        *_scope(results),
        "### M7 · Test designs and opening types",
        "",
        "Design counts give final exact / complete / attempts by smallest reference opening. "
        "Size uses minor mouth span divided by capture pitch.",
        "",
        *_openings(results),
    ]
    return "\n".join(lines)


def _train(root, label):
    from scripts import aperture_predict
    from scripts.specialist_study import inputs_for

    folder = root / "predictions" / label
    inputs, proof = inputs_for(root, label, "train")
    interrupted = 0

    def predictions():
        nonlocal interrupted
        for row in aperture_predict.full_rows(folder, inputs, proof):
            interrupted += int(row["failure"] == "interrupted")
            yield row

    summary = aperture_predict.summarize(predictions())
    require(summary == common.read_unique(folder / "train.summary"), "changed re-scan summary")
    counts = summary["counts"]
    return dict(
        n=counts["n"],
        raw=counts["exact"],
        interrupted=interrupted,
        failed=counts["inference_failures"],
    )


def render(root):
    from scripts.specialist_study import rows_for

    allowed = common.read_unique(root / "selection.json")["allowed"]
    results = {}
    for label, splits in sorted(allowed.items()):
        train = _train(root, label) if "train" in splits else None
        rows = chain.from_iterable(rows_for(root, label, s) for s in splits if s != "train")
        results[label] = collect(rows, train)
    return markdown(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(render(parser.parse_args().root))
