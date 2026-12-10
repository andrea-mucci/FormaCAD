"""Recount private Gen-59 evidence. Emit Markdown containing aggregate measurements only."""

import argparse
from collections import Counter
import math
from pathlib import Path

from formacad.data import programs
from formacad.data.private_io import read_unique
from formacad.eval import aligned_study as study, detail_study, geometry_v3
from formacad.kernel.axial_program import require
from scripts import (
    aligned_controls,
    aligned_panel as panel,
    calibrate_geometry,
    check_detail,
    fit_outliers,
    check_readability as common,
    detail_panel as old,
    supplement_controls,
    select_aligned as select,
)

STAGES = ("continuous", "final")
SCOPE = ("extra", "novel", "scope")
GROUPS = dict(held=programs.HOLDOUTS, extra=common.A6, novel=old.NOVEL, scope=panel.KINDS)
DASH = "—"


def table(headers, rows):
    def line(cells):
        require(len(cells) == len(headers), "wrong table width")
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join(line(row) for row in [headers, ["---"] * len(headers), *rows])


def ratio(num, den):
    return f"{num}/{den}" if den else DASH


def interval(k, n):
    if not n:
        return DASH
    z = 1.95996398454
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (
        f"{100 * p:.1f}% [{max(0, center - radius) * 100:.1f}, {min(1, center + radius) * 100:.1f}]"
    )


def joined(row, keys):
    return " / ".join(str(row.get(k, 0)) for k in keys)


def typed(row):
    return joined(row, ("complete", "geometry_v3"))


def stages(stats):
    return [*sorted(k for k in stats if k.startswith("pass")), *(s for s in STAGES if s in stats)]


def measures(stats, p, graded=True):
    row = stats[p]
    sizes = ("type", *detail_study.SIZES)
    return [
        joined(row, ("executable", "exact")),
        typed(row) if graded else DASH,
        joined(row, ("geometry", "geometry3")) if graded else DASH,
        " · ".join(ratio(stats[p + "/" + k]["exact"], stats[p + "/" + k]["n"]) for k in study.BINS),
        " · ".join(ratio(row.get(k, 0), row.get(k + "_n", 0)) for k in sizes),
        joined(row, ("count", "rim")),
    ]


HEADER = [
    "Build / exact",
    "Complete / v3",
    "2×2 / 3×3",
    "Exact by cuts",
    "Type by size",
    "Count / rims",
]


def load(root, name, split, policy, modes):
    """Match saved predictions, local reservation, all denominators and curve ties."""
    base = root / "scores" / name
    directory = next(
        (
            base / (mode + "-" + old.binding(policy))
            for mode in modes
            if (base / (mode + "-" + old.binding(policy)) / (split + ".summary")).exists()
        ),
        None,
    )
    require(directory is not None, "missing required score summary")
    seal = read_unique(root / (split + ".json"))
    expected = {old.key(p, i): p for p, i in panel.plan(split)}
    require(seal.keys() == expected.keys(), "missing inputs")
    seed = name.split("-")[-1]
    ticket = name + "-" + old.binding(policy) if split == "dev" else seed + "-" + split
    reservation = read_unique(root / "reservations" / (ticket + ".json"))
    bound = read_unique(base / (split + ".binding"))
    require(
        reservation == dict(bound, policy=policy)
        and bound["label"] == name
        and bound["split"] == split
        and bound["panel"] == old.binding(seal)
        and bound["weights"] == common.digest(root / "models" / (name + ".pt")),
        "wrong reservation",
    )
    rows = []
    for key, p in expected.items():
        row = read_unique(directory / (key + ".json"))
        require(
            row["panel"] == p
            and row["sha"]
            == seal[key]
            == row["draft"]["sha"]
            == (base / (key + ".claim")).read_text()
            and row["draft"] == read_unique(base / (key + ".draft")),
            "changed inference",
        )
        rows.append(row)
    count = {"P2": 2, "P2+DN": 2, "P3": 3, "AR": 1}[name.split("-")[0]]
    keys = ["raw", *(f"pass{i + 1}" for i in range(count))]
    require(all(r["raw"] == r[keys[-1]] for r in rows), "wrong final pass")
    curves = {}
    if directory.name.startswith("fit-"):
        keys.extend(STAGES)
        curves = {
            p: {s: list(study.curve([r for r in rows if r["panel"] == p], s)) for s in STAGES}
            for p in panel.GROUPS[split]
        }
        require(curves == read_unique(directory / (split + ".curves")), "changed operating curve")
    stats = {s: study.aggregate(rows, s) for s in keys}
    require(stats == read_unique(directory / (split + ".summary")), "changed tally")
    return stats, rows, curves, not directory.name.startswith("screen-")


def calibration(g, rim, add, dim):
    for control in (rim, add, dim):
        require(
            control["fully_evaluated"] == 500 and control["n"] >= 500, "unfinished pre-use controls"
        )
    fields = ", ".join(
        f"{n} {key}"
        for key, n in sorted(g["fields"].items())
        if key in ("depth", "diameter", "width", "length", "mouth", "shoulder", "x", "y")
    )
    return [
        "## Geometry calibration and pre-use controls",
        f"Pass counts out of 500 paired cut-bearing designs. Each design kept its field and direction throughout the curve ({fields}). The truth control compares the posed mesh to itself. These are calibration results.",
        table(
            ["Control", "2×2", "3×3", "v3"],
            [
                [k, *[g["counts"][k][m] for m in ("two", "three", "v3")]]
                for k in calibrate_geometry.CASES
            ],
        ),
        f"After bounded ICP, v3 samples vertices, edge midpoints and face centroids against continuous triangles in both directions. Each directed displacement cloud includes zero. Its width is the largest projected span over the nonzero directions of the 5³ integer lattice centred at zero. Require both maximum distances and the smaller directed width to be ≤{g['limit_mm']} mm. This detects opposing wall motion while limiting sideways matches near a recessed floor. Sampling, tessellation and residual alignment matter. Overflow fails all three scores.",
        "Each pre-use panel retained all failed attempts and added fresh cases until 500 were fully evaluated.",
        f"With supplied structure and pose, the rim test changed {rim.get('changed', 0)}/{rim.get('rims', 0)} reference rims including failed comparisons and flagged {rim.get('uncertain', 0)} uncertain at the initial margins. There were {rim.get('failed_rims', 0)} failed rim comparisons and {rim.get('failed', 0)}/{rim['n']} failed cases.",
        f"After deleting a supplied cut, the local test accepted proposals on {add.get('accepted', 0)}/{add['n']} attempts and restored exact structure in {add.get('restored', 0)}/{add['n']}. It made {add.get('spurious', 0)}/{add['n']} spurious additions to intact controls. Failed cases numbered {add.get('failed', 0)}. The combined strict 5:1 test alone {'enabled' if add['enable'] else 'disabled'} additions.",
        f"With supplied structure and perturbed dimensions, {dim.get('before', 0)}/{dim['n']} started within tolerance. After continuous fitting {dim.get('after', 0)}/{dim['n']} met tolerance. The denominator includes {dim.get('failed', 0)} failed cases.",
    ]


def development(root, selection):
    audit = selection["audit"]
    short = audit["rule1"]
    rule = audit["rule3"]
    runs = [*short["short"].values(), *audit["rule2"]]
    if rule["extension"]:
        runs.append(rule["extension"])
    rows = []
    for a in runs:
        name = a["label"]
        report = read_unique(root / "models" / (name + ".json"))
        require(
            common.digest(root / "models" / (name + ".json")) == a["report"],
            "changed training report",
        )
        stats, _, _, graded = load(root, name, "dev", {}, ("grade", "screen"))
        screen = read_unique(select.folder(root, name) / "dev.summary")
        require(old.binding(screen) == a["summary"], "changed selection evidence")
        require(report["arm"] in (*study.ARMS, "AR"), "unknown arm")
        run = f"{report['arm']} {report['programs'] // 1000}k × {report['examples'] / 1e6:g}M"
        for stage in stages(stats):
            s = stats[stage]
            require(
                all(
                    s[p][k] == screen[stage][p][k]
                    for p in ("train", "dev")
                    for k in ("executable", "exact")
                ),
                "changed screen",
            )
            rows.append(
                [
                    run,
                    stage,
                    f"{report['parameters']:,}",
                    f"{report['seconds']:.1f}",
                    s["train"]["exact"],
                    *measures(s, "dev", graded),
                ]
            )
    policy = selection["policy"]
    name = select.label(selection["arm"], selection["count"], selection["presentations"])
    initial = {k: policy[k] for k in ("rims", "add")}
    stats, _, _, _ = load(root, name, "dev", initial, ("fit",))
    for stage in stages(stats):
        rows.append(
            [
                "Tuning",
                stage,
                DASH,
                DASH,
                stats[stage]["train"]["exact"],
                *measures(stats[stage], "dev"),
            ]
        )
    status = rule["status"]
    require(status in ("evaluated", "ineligible", "budget omission"), "unfinished schedule")
    return [
        "## Development and selection",
        "Each run used one seed. Fresh and re-scanned training counts each have 1,000 attempts. Times and parameter counts repeat across passes of one model. A dash denotes an unmeasured or inapplicable result. Tuning rows use the selected model at the initial margins.",
        "Throughout, passes are raw network outputs. Continuous and final are after solver. Complete includes STEP reopening. Exact strata use 0, 1, 2 and 3–4 source cuts. Type requires the correct single operation kind on one-cut designs, shown overall and by opening span below 8, 8–16, 16–32 and at least 32 pixels. Rim agreement includes absent rims.",
        table(
            [
                "Arm, designs × presentations",
                "Stage",
                "Parameters",
                "Seconds",
                "Rescan exact",
                *HEADER,
            ],
            rows,
        ),
        f"Historical A8 and AR scored 397 and 424 exact on a different 1,000-design panel. The fixed floor was 444. P3 was {'omitted for budget' if short['drop_p3'] else 'included'}. Rule 1 selected {selection['arm']}.",
        f"The 192k re-scan gap was {100 * rule['rescan_gap']:.2f} points. Loss declined {100 * rule['tail_loss']['decline_fraction']:.2f}% across the final two 5% windows. Extension status was {status}. Selection locked {selection['count']:,} designs and {selection['presentations']:,} presentations. Development set the sibling flip margin to {policy['m1']:.0%} and uncertainty margin to {policy['m2']:.0%}.",
    ]


def ladder(final, controls):
    fields = ("executable", "exact", "complete", "geometry", "geometry3", "geometry_v3")
    rows = []
    for label in ("a · Constant", "b · Bounding box", "c · Retrieval", "d · Numerical rule"):
        t = controls[label[0]]
        require(t["n"] == 2000, "incomplete comparison control")
        rows.append([label, joined(t, fields), interval(t["complete"], t["n"]), DASH, DASH, DASH])
    for label, methods in [("e · Raw network", ("raw",)), ("f · Continuous then local", STAGES)]:
        cells = []
        for stats in final.values():
            for method in methods:
                t = stats[method]["test"]
                n = t["returned"]
                cells.append(
                    [
                        joined(t, fields),
                        interval(t["complete"], t["n"]),
                        interval(n, t["n"]) if method != "raw" else DASH,
                        interval(t["returned_complete"], n),
                        interval(t["returned_geometry_v3"], n),
                    ]
                )
        rows.append([label, *["<br>".join(col) for col in zip(*cells, strict=True)]])
    return [
        "## Confirmation on fresh designs",
        "Seeds appear in ascending order. In row f each seed has two lines, continuous first and local second. Brackets give 95% Wilson intervals across designs within a seed. The three seeds share designs. All rows use the same 2,000 captures. The four deterministic controls have no return policy. The fixed program, measured box proxy, 96k nearest neighbour and pooled 64² numerical rule follow [Gen-58](GEN58.md). Retrieval searches both poses per training design and accumulates distances in float64. Local verification recomputes retrieval, checks all typed results and replays three full cases.",
        table(
            [
                "Rung",
                "Build / exact / complete / 2×2 / 3×3 / v3",
                "All complete",
                "Return coverage",
                "Returned typed complete",
                "Returned geometry v3",
            ],
            rows,
        ),
    ]


def group_cell(stats, p, typed_panel):
    def stage(s):
        row = stats[s][p]
        complete = str(row["complete"]) if typed_panel else DASH
        result = f"{complete}/{row['geometry_v3']}"
        if s != "raw":
            c = str(row["returned_complete"]) if typed_panel else DASH
            result += f" ({row['returned']}→{c}/{row['returned_geometry_v3']})"
        return result

    return " · ".join(stage(s) for s in ("raw", *STAGES))


def groups(final):
    rows = []
    for p, names in GROUPS.items():
        for key in [p, *(p + "/group/" + k for k in names)]:
            n = panel.SIZE[p] if key == p else panel.SIZE[p] // len(names)
            require(
                all(stats["raw"][key]["n"] == n for stats in final.values()), "missing held group"
            )
            rows.append(
                [
                    key.replace("/group/", " · "),
                    n,
                    *[group_cell(s, key, p == "held") for s in final.values()],
                ]
            )
    return [
        "## Held groups and scope",
        "Read each cell as raw · continuous · local. Each pair counts complete / v3 across all attempts. Parentheses give returns → complete / v3 among returns. The three scope panels have no typed reference. Their false returns equal returns minus v3 passes among returns.",
        table(["Panel and class", "Attempts", *study.SEEDS], rows),
    ]


def operating(points):
    require(points and points[0]["n"] == 0 and points[0]["total"] > 0, "invalid curve")
    # Sample actual observed thresholds, never interpolate through a tie.
    result = []
    for share in (0.25, 0.5, 0.75, 1):
        p = next(x for x in points if x["n"] >= share * points[-1]["n"])
        if not p["n"]:
            return DASH
        result.append(
            f"{p['threshold']:.4g} → {p['n']} ({100 * p['complete'] / p['n']:.1f}%, {100 * p['geometry_v3'] / p['n']:.1f}%)"
        )
    return " · ".join(result)


def decisions(stats, curves):
    rows = []
    points = []
    for seed, values in stats.items():
        for stage in STAGES:
            for label in study.CLASSES:
                r = values[stage].get("test/" + label, {})
                n = r.get("n", 0)
                rows.append(
                    [
                        seed,
                        stage,
                        label,
                        ratio(n, 2000),
                        ratio(r.get("complete", 0), n),
                        ratio(r.get("geometry_v3", 0), n),
                    ]
                )
            points.append([seed, stage, operating(curves[seed]["test"][stage])])
    return [
        "## Three decisions on the 2,000 fresh designs",
        "Questions retain the unresolved feature list privately. Only unconditional returns count toward H5. Refusal scores describe the underlying draft.",
        table(["Seed", "After solver", "Decision", "Share", "Typed complete", "Geometry v3"], rows),
        "[The full curve](GEN59-coverage.svg) sweeps every distinct held discrepancy among eligible returns, with ties together. Other verifier checks stay fixed. Below are the first thresholds attaining 25%, 50%, 75% and 100% of each route’s maximum return count. Divide the count by 2,000 for coverage.",
        table(["Seed", "After solver", "Threshold → count (complete %, v3 %)"], points),
    ]


def delta(rows, a, b, metric):
    changes = Counter(
        int(y.get(metric, 0)) - int(x.get(metric, 0)) for x, y in ((a(r), b(r)) for r in rows)
    )
    return f"+{changes[1]} / −{changes[-1]}"


def shifts(seed, stats, rows):
    pairs = {p: [r for r in rows if r["panel"] == p] for p in panel.SHIFTS}
    ref = pairs["ordinary"]
    result = []
    for p, items in pairs.items():
        matched = list(zip(ref, items, strict=True))
        require(
            len(matched) == 500
            and all(
                x["signature"] == y["signature"] and x["truth"] == y["truth"] for x, y in matched
            ),
            "unpaired shift",
        )
        cells = []
        for s in ("raw", *STAGES):

            def gains(metric):
                return delta(matched, lambda pair: pair[0][s], lambda pair: pair[1][s], metric)

            cells.append(gains("complete") + " · " + gains("geometry_v3"))
        result.append([seed, p, group_cell(stats, p, True), *cells])
    return result


def changes(seed, rows):
    rows = [r for r in rows if r["panel"] == "test"]
    invalid = [r for r in rows if not r["raw"].get("executable")]
    from formacad.solvers.local_search import cause

    def reason(row):
        key = row["fit"].get("raw_failure")
        if not key:
            return "unclassified"
        if key == "absent":
            return key
        return cause(ValueError(key))

    counts = Counter(map(reason, invalid))
    repaired = sum(bool(r["fit"].get("repaired")) for r in invalid)
    details = ", ".join(f"{key} {n}" for key, n in sorted(counts.items())) or DASH
    gains = [
        delta(rows, lambda r: r["continuous"], lambda r: r["final"], k)
        for k in ("exact", "complete", "geometry_v3")
    ]
    return [seed, ratio(len(invalid), len(rows)), repaired, details, *gains]


def diagnostics(rows):
    """Keep simultaneous edits together and compare fields only on the same designs."""
    kinds = ("rim", "sibling", "count", "remove", "add")
    edits = Counter()
    groups = {k: [] for k in (*kinds, "multiple", "none")}
    fields = {k: Counter() for k in fit_outliers.FIELDS}
    matched = 0
    for row in rows:
        if row["panel"] != "test":
            continue
        info = row["fit"]
        actions = [item["action"] for item in info.get("actions", [])]
        require(all(a in kinds for a in actions), "unknown edit")
        edits.update(actions)
        key = actions[0] if len(actions) == 1 else "multiple" if actions else "none"
        groups[key].append(row)
        if row["raw"].get("exact") and row["continuous"].get("exact"):
            matched += 1
            fit_outliers.record(fields, row["truth"], row["draft"]["passes"][-1], info)

    cells = {}
    for key, group in groups.items():
        change = delta(group, lambda r: r["continuous"], lambda r: r["final"], "exact")
        prefix = f"{edits[key]} · " if key in kinds else ""
        cells[key] = f"{prefix}{len(group)} ({change})"
    cells["Matched designs"] = str(matched)
    for field, counts in fields.items():
        cells[field] = (
            f"{counts['n']} · {counts['before']} → {counts['miss']} "
            f"(+{counts['gained']} / −{counts['lost']})"
        )
    return cells


def diagnostic_tables(by_seed):
    def rows(names):
        return [[k, *(values[k] for values in by_seed.values())] for k in names]

    return [
        "### Which edits helped and which dimensions still missed?",
        "For each edit kind the first count includes all applied operations. The second counts designs with only that one edit. Parentheses show designs gaining / losing exact structure from continuous to local, including drafts sent for review or refused. Multiple edits share one outcome per design. The design counts partition the 2,000 attempts.",
        table(
            ["Edit", *by_seed],
            rows(("rim", "sibling", "count", "remove", "add", "multiple", "none")),
        ),
        "On fresh designs with exact structure both before and after continuous fitting, each cell gives matched values · raw network misses → after solver misses (corrected / newly missed). The limit is 1° for yaw and 1 mm otherwise. Repeated tools can match different instances at each stage. Omitted yaw counts as zero.",
        table(["Field", *by_seed], rows(("Matched designs", *fit_outliers.FIELDS))),
    ]


def targets(results):
    names = [
        "H1 · Four geometry controls",
        "H2 · Raw exact by cuts ≥93 / 72 / 50 / 30%",
        "H3 · Final type ≥85%, tiny ≥70%, rims ≥93%",
        "H4 · Final complete ≥35%, given exact ≥70%, dimension control ≥75%",
        "H5 · Returned complete ≥75%, share ≥25%, wrong returns ≤2% of attempts in extra / novel / scope",
        "H6 · Absolute re-scan gap ≤5 points",
        "H7 · Executable raw ≥98%",
    ]

    def verdict(value):
        return " · ".join(
            "pass" if x else "miss" for x in (value if isinstance(value, list) else [value])
        )

    rows = [
        [name, *[verdict(results[s][f"H{i}"]) for s in study.SEEDS]]
        for i, name in enumerate(names, 1)
    ]
    return ["## Targets by seed", table(["Criterion in component order", *study.SEEDS], rows)]


def coverage_svg(curves):
    """Plot every attainable nonempty return set. Never interpolate a tied group."""
    width = 1120
    maximum = max(
        [0.3]
        + [
            p["n"] / p["total"]
            for c in curves.values()
            for series in c["test"].values()
            for p in series
        ]
    )
    xmax = math.ceil(10 * maximum) / 10
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="410" viewBox="0 0 1120 410" font-family="sans-serif" fill="#192d3d">',
        "<title>Typed completion among returned drafts at every attainable coverage</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="30" font-size="20" font-weight="bold">Typed complete among returned drafts (%)</text>',
        '<text x="24" y="56" fill="#24759c">Continuous fit</text><text x="175" y="56" fill="#b64520">Local decisions</text>',
        '<text x="355" y="56">Dots mark the widest return set. Dashed lines mark the joint target.</text>',
    ]
    for i, seed in enumerate(study.SEEDS):
        left = 55 + i * 367

        def x(f):
            return left + 295 * f / xmax

        def y(f):
            return 330 - 220 * f

        parts.append(f'<text x="{left}" y="92" font-weight="bold">Seed {seed}</text>')
        for tick in (0, 25, 50, 75, 100):
            yy = y(tick / 100)
            parts.append(
                f'<path d="M{left} {yy}h295" stroke="#d7dfe4"/><text x="{left - 9}" y="{yy + 5}" font-size="13" text-anchor="end">{tick}</text>'
            )
        for j in range(6):
            parts.append(
                f'<text x="{x(xmax * j / 5)}" y="353" text-anchor="middle" font-size="13">{round(xmax * 20 * j)}</text>'
            )
        parts.append(
            f'<path d="M{x(0.25)} 110V330M{left} {y(0.75)}h295" stroke="#627379" stroke-dasharray="4 4"/>'
        )
        for stage, color in zip(STAGES, ("#24759c", "#b64520"), strict=True):
            line = []
            for p in curves[seed]["test"][stage]:
                if p["n"]:
                    xx, yy = x(p["n"] / p["total"]), y(p["complete"] / p["n"])
                    line.append(f"M{xx:.3f} {yy:.3f}" if not line else f"H{xx:.3f}V{yy:.3f}")
            if line:
                parts.append(
                    f'<path d="{"".join(line)}" fill="none" stroke="{color}" stroke-width="1.5"/><circle cx="{xx}" cy="{yy}" r="4" fill="{color}"/>'
                )
    parts.append(
        '<text x="560" y="390" text-anchor="middle">Returned share of all 2,000 attempts (%)</text></svg>'
    )
    return "\n".join(parts) + "\n"


def replay_panel(root, split, rows):
    """Check all sealed labels. Rebuild fixed saved predictions without new inference."""
    verified = rebuilt = 0
    for (p, i), row in zip(panel.plan(split), rows, strict=True):
        meta, obs, target = old.read(root, old.key(p, i), row["sha"])
        require(all(k in row and row[k] == v for k, v in meta.items()), "changed labels")
        verified += 1
        if split == "dev" or i not in (0, panel.SIZE[p] // 2, panel.SIZE[p] - 1):
            continue
        codes = {
            f"pass{j}": code for j, code in enumerate(row["draft"].get("passes", [None] * 2), 1)
        }
        codes.update(continuous=row["fit"].get("continuous"), final=row["code"])
        for stage, code in codes.items():
            grade = geometry_v3.grade(meta["truth"], code, target)
            score = row[stage]
            require(
                all(grade.get(k, 0) == score.get(k, 0) for k in study.FIELDS),
                "kernel replay mismatch",
            )
            features = detail_study.features(
                meta["truth"], code if grade.get("executable") else None, float(obs["pitch_mm"])
            )
            require(features == score["features"], "feature replay mismatch")
        rebuilt += 1
    return verified, rebuilt


def replay(root, seed):
    choice = read_unique(root / "selection.json")
    name = check_detail.name(choice["arm"], choice["count"], choice["presentations"], seed)
    for split, modes in [("dev", ("screen",)), ("test", ("fit",)), ("shift", ("fit",))]:
        _, rows, _, _ = load(root, name, split, choice["policy"], modes)
        print(split, *replay_panel(root, split, rows), flush=True)


def report(root, figure=None):
    g = calibrate_geometry.verified(root / "controls", check_meshes=True)
    rim, add, dim = [supplement_controls.verified(root, k) for k in ("rim", "add", "dimensions")]
    selection = read_unique(root / "selection.json")
    require(selection["controls"] == dict(rim=rim, add=add), "changed oracle controls")
    require(selection["arm"] in (*study.ARMS, "AR"), "unknown selection")
    policy = selection["policy"]
    out = calibration(g, rim, add, dim) + development(root, selection)
    auxiliary = {}
    final, curves, results = {}, {}, {}
    passes, repairs, shift, checks = [], [], [], []
    details = {}
    for seed in study.SEEDS:
        name = check_detail.name(
            selection["arm"], selection["count"], selection["presentations"], seed
        )
        dev, _, _, _ = load(root, name, "dev", policy, ("grade", "screen", "fit"))
        stats, rows, points, _ = load(root, name, "test", policy, ("fit",))
        final[seed], curves[seed] = stats, points
        raw = dict(stats["raw"], train=dev["raw"]["train"])
        results[seed] = study.targets(
            raw, stats["final"], g["passed"], dim.get("after", 0), dimension_n=dim["n"]
        )
        gap = 100 * (raw["train"]["exact"] / 1000 - raw["test"]["exact"] / 2000)
        checks.append(
            [
                seed,
                f"{gap:+.2f}",
                *[
                    " · ".join(
                        [
                            ratio(stats[s]["test"]["complete"], stats[s]["test"]["exact"]),
                            *(ratio(stats[s][p]["wrong"], panel.SIZE[p]) for p in SCOPE),
                        ]
                    )
                    for s in STAGES
                ],
            ]
        )
        for stage in stages(stats):
            rescan = dev[stage]["train"]["exact"] if stage.startswith("pass") else DASH
            passes.append([seed, stage, rescan, *measures(stats[stage], "test")])
        repairs.append(changes(seed, rows))
        details[seed] = diagnostics(rows)
        shifted, paired, _, _ = load(root, name, "shift", policy, ("fit",))
        shift.extend(shifts(seed, shifted, paired))
        for source, names in ((stats, GROUPS), (shifted, panel.SHIFTS)):
            for p in names:
                cells = []
                for stage in stages(source):
                    if not stage.startswith("pass"):
                        continue
                    row = source[stage][p]
                    typed_counts = joined(row, ("exact", "complete")) if p not in SCOPE else "— / —"
                    cells.append(f"{row['executable']} / {typed_counts} / {row['geometry_v3']}")
                auxiliary.setdefault(p, []).append(" → ".join(cells))
    out += ladder(final, aligned_controls.verified(root))
    out += [
        "Each seed attempted 2,000 fresh designs and 1,000 training re-scans. The final pass is the raw draft. Every failed attempt remains in its stratum.",
        table(["Seed", "Stage", "Rescan exact", *HEADER], passes),
        "Gap is raw re-scan minus fresh exact in points. Each route shows complete given exact, then wrong returns per attempt on extra, novel and scope.",
        table(["Seed", "Gap", "Continuous", "Local"], checks),
        "Mechanical repairs are counted separately from raw successes. Gains and losses compare the local decision with continuous fitting on the same designs.",
        table(
            ["Seed", "Raw invalid", "Repaired", "Causes", "Exact ±", "Complete ±", "v3 ±"], repairs
        ),
    ]
    out += diagnostic_tables(details) + targets(results) + decisions(final, curves) + groups(final)
    out += [
        "## Raw passes on the additional panels",
        "Each cell follows the network passes in order. Counts give executable / exact / complete / v3. Scope panels lack typed labels.",
        table(
            ["Panel", "Attempts", *study.SEEDS],
            [[p, panel.SIZE[p], *v] for p, v in auxiliary.items()],
        ),
        "## Paired capture shifts",
        "Each row covers the same 500 designs. Totals follow the held-group notation above. Changes show gains and losses against the ordinary scan at the same stage, first complete and then v3.",
        table(
            [
                "Seed",
                "Capture",
                "Raw · continuous · local",
                "Raw changes",
                "Continuous changes",
                "Local changes",
            ],
            shift,
        ),
    ]
    if figure is not None:
        figure.write_text(coverage_svg(curves))
    return "\n\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--figure", type=Path, help="Aggregate coverage SVG")
    parser.add_argument(
        "--audit-seed",
        type=int,
        choices=study.SEEDS,
        help="Check all labels and replay a fixed kernel sample instead of printing tables",
    )
    args = parser.parse_args()
    try:
        if args.audit_seed is not None:
            replay(args.root, args.audit_seed)
        else:
            print(report(args.root, args.figure))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise SystemExit(
            "Missing or inconsistent private benchmark evidence (" + type(exc).__name__ + ")"
        ) from None
