"""Re-tally locked Gen-61 outcomes. Emit aggregate Markdown only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from formacad.inspect import scan_screen
from formacad.kernel.axial_program import require
from scripts import aperture_panel as panel, check_readability as common, detail_panel

BINS = ("<4", "4-6", "6-8", "8-12", "12-16", "16+")
SMALL = ("4-6", "6-8")
FOUND_BINS = ("no cuts", "none", "some", "all")
STAGES = ("raw", "continuous", "final")
REASONS = ("fit_rejected", "wrong_minimum", "bad_start", "not_observable", "unresolved")


def ratio(a, b):
    return f"{a}/{b} ({100 * a / b:.2f}%)" if b else "0/0 (undefined)"


def flag(test):
    return "pass" if test else "miss"


def table(headers, rows):
    def display(value):
        # These tables all use the same release size and presentation count.
        name = str(value)
        label = re.fullmatch(r"(continued-)?defect-(P2|T1)-192000-2400000-([0-9]+)", name)
        if label:
            continued, architecture, seed = label.groups()
            return f"{architecture} {seed}" + (" continued" if continued else "")
        return name

    lines = [
        "| " + " | ".join(map(display, headers)) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        require(len(row) == len(headers), "ragged result table")
        lines.append("| " + " | ".join(map(display, row)) + " |")
    return [*lines, ""]


def accumulator():
    return dict(
        stages=defaultdict(Counter),
        designs=defaultdict(Counter),
        first_pass=defaultdict(Counter),
        openings=defaultdict(Counter),
        changes=defaultdict(Counter),
        flips=defaultdict(Counter),
        small_seconds=0.0,
        unknown_seconds=0.0,
        unknown_timings=0,
        trials=Counter(),
        fits=0,
    )


def inference_counts(failure):
    return dict(
        interrupted=int(failure == "interrupted"),
        other_failures=int(bool(failure) and failure != "interrupted"),
    )


def accumulate(total, row, *, inference_failure=None):
    panel_name = row["panel"]
    groups = [panel_name]
    if row["group"]:
        groups.append(panel_name + "/" + row["group"])
    if inference_failure:
        require(
            not row["raw"]["executable"] and row["final"]["decision"] != "return",
            "failed inference produced a return or executable raw draft",
        )
    for group in groups:
        total["stages"]["raw", group].update(inference_counts(inference_failure))
    for stage in STAGES:
        source = row[stage]
        for group in groups:
            c = total["stages"][stage, group]
            c.update(n=1)
            for k in ("executable", "exact", "complete", "geometry_v3"):
                c[k] += int(source.get(k) or 0)
            if stage != "raw":
                decision = source["decision"]
                before = source["decision_before_scope"]
                require(
                    decision in ("return", "ask", "refuse")
                    and before in ("return", "ask", "refuse")
                    and (decision != "return" or before == "return"),
                    "unexpected routing decision",
                )
                returned, eligible = decision == "return", before == "return"
                wrong = not bool(source.get("geometry_v3"))
                c.update(
                    verified=int(bool(source["verified"])),
                    returned=returned,
                    wrong=returned and wrong,
                    returned_complete=returned and bool(source.get("complete")),
                    returned_v3=returned and not wrong,
                    asked=decision == "ask",
                    eligible=eligible,
                    eligible_wrong=eligible and wrong,
                    caught=eligible and wrong and not returned,
                )
    if panel_name != "test":
        return
    o = row["openings"]
    require(
        o["smallest"] in (*BINS, "no cuts") and set(o["bins"]) <= set(BINS),
        "missing labelled opening sizes",
    )
    outcome = dict(n=1, exact=row["final"]["exact"], complete=row["final"]["complete"])
    total["designs"][o["smallest"]].update(outcome)
    openings = sum(v["n"] for v in o["bins"].values())
    found = sum(v["first_found"] for v in o["bins"].values())
    require(
        (openings == 0) == (o["smallest"] == "no cuts") and 0 <= found <= openings,
        "inconsistent first-pass opening counts",
    )
    if not openings:
        cohort = "no cuts"
    elif not found:
        cohort = "none"
    else:
        cohort = "all" if found == openings else "some"
    total["first_pass"][cohort].update(outcome)
    for k, v in o["bins"].items():
        total["openings"][k].update(v)
    for k, v in row["type_changes"].items():
        total["changes"][k].update(v)
    for k, v in row["small_flips"].items():
        total["flips"][k].update(v)
    total["trials"].update(row.get("small_trials", {}))
    total["small_seconds"] += row["small_seconds"]
    unknown = row.get("small_seconds_unknown", 0.0)
    total["unknown_seconds"] += unknown
    total["unknown_timings"] += int(unknown > 0)
    total["fits"] += 1


def small_results(s):
    designs = sum((s["designs"][k] for k in ("<4", *SMALL)), Counter())
    openings = sum((s["openings"][k] for k in SMALL), Counter())
    return designs, openings


def decisions(s):
    stages = s["stages"]
    raw, final, rescan = (stages["raw", "test"], stages["final", "test"], stages["raw", "train"])
    require(final["n"] == raw["n"] == 2000 and rescan["n"] == 1000, "incomplete ordinary panel")
    require(
        all(stages["final", p]["n"] == panel.SIZE[p] for p in panel.SCOPE)
        and all(stages["continuous", p]["n"] == panel.SIZE[p] for p in panel.SHIFT),
        "missing panels",
    )
    require(
        sum(v["n"] for v in s["designs"].values()) == 2000 and s["fits"] == 2000,
        "incomplete opening evidence",
    )
    d, f = small_results(s)
    ordinary = stages["continuous", "ordinary"]["complete"]
    return dict(
        L1=[100 * final["complete"] >= 54 * final["n"]],
        L2=[
            100 * final["returned"] >= 30 * final["n"],
            final["returned"] > 0 and 100 * final["returned_complete"] >= 85 * final["returned"],
            final["returned"] > 0 and 100 * final["returned_v3"] >= 97 * final["returned"],
        ],
        L3=[100 * stages["final", p]["wrong"] <= 2 * stages["final", p]["n"] for p in panel.SCOPE],
        L4=[
            d["n"] > 0 and 2 * d["exact"] >= d["n"],
            f["n"] > 0 and 100 * f["final_right"] >= 72 * f["n"],
        ],
        L5=[
            ordinary > 0 and 4 * stages["continuous", p]["complete"] >= 3 * ordinary
            for p in ("correlated", "patch")
        ],
        L6=[
            100 * raw["executable"] >= 98 * raw["n"],
            abs(2 * rescan["exact"] - raw["exact"]) <= 100,
        ],
    )


def inference_tables(scores):
    names = list(scores)
    lines = [
        "### Inference failures and scope sensitivity",
        "",
        "Each cell starts with interrupted / other failed model predictions. The denominator includes every attempted case. On scope panels, the remaining values give abstentions (questions and refusals, including failed predictions), observed wrong returns / attempts for L3, and a sensitivity calculation that counts every interrupted prediction as a wrong return. A further bound includes any other failed predictions. Affected scope classes appear under their panel.",
        "",
    ]
    rows = []
    for p in (*panel.GROUPS["test"], *panel.GROUPS["train"], *panel.GROUPS["shift"]):
        groups = [p]
        if p in panel.SCOPE:
            groups += sorted(
                {
                    group
                    for s in scores.values()
                    for (stage, group), c in s["stages"].items()
                    if stage == "raw"
                    and group.startswith(p + "/")
                    and (c["interrupted"] or c["other_failures"])
                }
            )
        for group in groups:
            n = scores[names[0]]["stages"]["raw", group]["n"]
            cells = []
            for s in scores.values():
                raw = s["stages"]["raw", group]
                require(n > 0 and raw["n"] == n, "different inference denominators")
                interrupted, other = raw["interrupted"], raw["other_failures"]
                cell = f"{interrupted}/{other}"
                if p in panel.SCOPE:
                    final = s["stages"]["final", group]
                    abstained, wrong = n - final["returned"], final["wrong"]
                    require(
                        final["n"] == n
                        and interrupted + other <= abstained
                        and 0 <= wrong <= final["returned"] <= n,
                        "invalid scope failure counts",
                    )
                    cell += f" · {abstained} · {ratio(wrong, n)} → {ratio(wrong + interrupted, n)}"
                    if other:
                        cell += f" → {ratio(wrong + interrupted + other, n)}"
                cells.append(cell)
            rows.append([group, n, *cells])
    return lines + table(["Panel or affected scope class", "Attempts", *names], rows)


def confirmation_tables(scores):
    names = list(scores)
    lines = [
        "## Confirmation decisions",
        "",
        "Each seed has 2,000 ordinary attempts. L2 lists coverage, typed completeness and v3 among returns. L3 follows the five scope panels below. L4 lists exact structure below eight pixels and correct type at 4–8 pixels. L5 lists correlated noise and patches. L6 lists executable drafts and the re-scan gap.",
        "",
    ]
    lines += table(
        ["Model", *("L" + str(i) for i in range(1, 8))],
        [
            [key, *("/".join(map(flag, v)) for v in decisions(s).values()), "reported"]
            for key, s in scores.items()
        ],
    )
    lines += table(
        ["Raw network", "Executable", "Exact structure", "Re-scan exact", "Gap (points)"],
        [
            [
                k,
                ratio(s["stages"]["raw", "test"]["executable"], 2000),
                ratio(s["stages"]["raw", "test"]["exact"], 2000),
                ratio(s["stages"]["raw", "train"]["exact"], 1000),
                f"{abs(2 * s['stages']['raw', 'train']['exact'] - s['stages']['raw', 'test']['exact']) / 20:.2f}",
            ]
            for k, s in scores.items()
        ],
    )
    small_rows = []
    for name, result in scores.items():
        designs, openings = small_results(result)
        small_rows.append(
            [
                name,
                ratio(designs["exact"], designs["n"]),
                ratio(openings["final_right"], openings["n"]),
            ]
        )
    lines += table(
        [
            "After solver",
            "Final exact among designs below 8 px",
            "Correct type among 4–8 px openings",
        ],
        small_rows,
    )
    rows = []
    for name, s in scores.items():
        for stage in ("continuous", "final"):
            c = s["stages"][stage, "test"]
            rows.append(
                [
                    name,
                    stage,
                    ratio(c["exact"], c["n"]),
                    ratio(c["complete"], c["n"]),
                    ratio(c["returned"], c["n"]),
                    ratio(c["returned_complete"], c["returned"]),
                    ratio(c["returned_v3"], c["returned"]),
                    c["asked"],
                    c["n"] - c["returned"] - c["asked"],
                ]
            )
    lines += table(
        [
            "After solver",
            "Fit",
            "Exact",
            "Complete",
            "Returned",
            "Typed complete among returns",
            "v3 among returns",
            "Ask",
            "Refuse",
        ],
        rows,
    )
    lines += inference_tables(scores)
    lines += [
        "### Held groups and capture shifts",
        "",
        "Each cell gives raw exact, followed by continuous complete and final complete. The ten shift conditions use paired designs. L5 compares continuous completion to the ordinary capture.",
        "",
    ]
    keys = ["held", *("held/" + k for k in panel.programs.HOLDOUTS), *panel.SHIFT]

    def group_cell(s, key):
        return " · ".join(
            str(s["stages"][stage, key]["exact" if stage == "raw" else "complete"])
            for stage in STAGES
        )

    lines += table(
        ["Group", "Attempts", *names],
        [
            [
                k,
                scores[names[0]]["stages"]["raw", k]["n"],
                *(group_cell(s, k) for s in scores.values()),
            ]
            for k in keys
        ],
    )
    lines += [
        "### Opening size and localization",
        "",
        "The size is the minor entry span on the reference drawing divided by the capture pitch. A repeated operation is counted once. The next two tables give final exact / complete / designs, grouped first by smallest opening, then by the fraction of labelled openings found on the first pass.",
        "",
    ]

    def design_cell(s, k, grouping="designs"):
        c = s[grouping][k]
        return f"{c['exact']}/{c['complete']}/{c['n']}"

    lines += table(
        ["Smallest opening (px)", *names],
        [[k, *(design_cell(s, k) for s in scores.values())] for k in ("no cuts", *BINS)],
    )

    require(
        all(sum(c["n"] for c in s["first_pass"].values()) == 2000 for s in scores.values()),
        "incomplete first-pass design cohorts",
    )
    lines += table(
        ["Reference openings found in first pass", *names],
        [[k, *(design_cell(s, k, "first_pass") for s in scores.values())] for k in FOUND_BINS],
    )

    def opening_cell(s, k):
        c = s["openings"][k]
        counts = "/".join(str(c[x]) for x in ("top8", "top12", "final_found", "final_right", "n"))
        return f"{ratio(c['first_found'], c['n'])} · {counts}"

    lines += [
        "The percentage below is the first-pass found rate. The five counts give target anchors in the top 8 and top 12, final matches, final type correct and all labelled openings.",
        "",
    ]
    lines += table(
        ["Opening (px)", *names],
        [[k, *(opening_cell(s, k) for s in scores.values())] for k in BINS],
    )

    def changes(s, k):
        c = s["changes"][k]
        f = s["flips"][k]
        return f"{f['fixed']}/{f['broke']}/{f['flips']} · {c['fixed']}/{c['broke']}/{c['n']}"

    keys = sorted(
        {
            k
            for s in scores.values()
            for k in (s["changes"].keys() | s["flips"].keys())
            if k.rsplit("/", 1)[1] in ("4-6", "6-8", "8-12") or k in s["flips"]
        }
    )
    lines += [
        "Each cell first gives B2 correct types gained / lost / five-way flips applied, followed by correct types gained / lost / all reference operations across all edits. Each pattern is one operation. An unmatched flip has no assignable reference type. All small drafted openings enter the solver comparison. A closed gate or an inconclusive comparison can leave the type unchanged.",
        "",
    ]
    lines += table(
        ["Family / pixels", *names], [[k, *(changes(s, k) for s in scores.values())] for k in keys]
    )
    lines += table(
        [
            "Model",
            "Compared / fully tested / unique winner",
            "Extra seconds per attempted design (lower–upper)",
            "Interrupted timings",
        ],
        [
            [
                k,
                "/".join(str(s["trials"][k]) for k in ("attempted", "complete", "winner")),
                f"{s['small_seconds'] / s['fits']:.3f}–{(s['small_seconds'] + s['unknown_seconds']) / s['fits']:.3f}",
                s["unknown_timings"],
            ]
            for k, s in scores.items()
        ],
    )
    return lines


def continuation_timing(pilot):
    """Project local wall time from optimizer updates 2–40, including thermal pauses."""
    first, last = pilot["history"][0], pilot["history"][-1]
    require(
        pilot["timing"]
        and pilot["defects"]
        and pilot["arm"] == "P2"
        and pilot["seed"] == 6001
        and pilot["programs"] == pilot["examples"] == 2560
        and pilot["earlier_presentations"] == 2_400_000
        and pilot["peak_lr"] == 0.000175
        and pilot["schedule"] == "warmup-cosine-zero"
        and pilot["batch_size"] == 64
        and first["attempt"] == last["attempt"]
        and first["step"] == 1
        and last["step"] == pilot["steps"] == 40,
        "unexpected local continuation pilot",
    )
    timed_steps = last["step"] - first["step"]
    wall = (last["session_wall_seconds"] - first["session_wall_seconds"]) / timed_steps
    active = (last["active_seconds"] - first["active_seconds"]) / timed_steps
    require(0 < active <= wall, "invalid local pilot timing")
    schedule = 2_400_000 // pilot["batch_size"]
    hours = wall * schedule / 3600
    return dict(
        steps=pilot["steps"],
        timed_post_warmup_steps=timed_steps,
        schedule_steps=schedule,
        synchronized_active_seconds=pilot["seconds"],
        peak_reserved_bytes=pilot["peak_reserved_bytes"],
        wall_seconds_per_step=wall,
        active_seconds_per_step=active,
        projected_wall_hours=hours,
        cpu_thermal_pause_seconds=pilot["cpu_rest"],
        limit_wall_hours=10,
        skip=hours > 10,
    )


def checked_timing(root):
    folder = root / "local-training"
    pilot = common.read_unique(folder / "continued-defect-timing-P2-2560-2560-6001.json")
    parent = root / "models" / "defect-P2-192000-2400000-6001.pt"
    require(pilot["parent_sha256"] == common.digest(parent), "changed local pilot parent")
    return continuation_timing(pilot)


def training_tables(root):
    from scripts import aperture_predict as predict

    choice = common.read_unique(root / "training-decision.json")
    longer = "continued-" + predict.BASE[0]
    labels = [*predict.BASE, predict.T1]
    if choice["rule9"] is not None:
        labels.append(longer)
    results = {label: predict.development(root, label) for label in labels}
    require(
        choice
        == predict.rules(
            [results[k] for k in predict.BASE], results[predict.T1], results.get(longer)
        ),
        "training selection differs from development rows",
    )
    lines = [
        "## B5 · First-pass proposals and schedule",
        "",
        "All development models saw the same 1,000 designs. Top-8 and top-12 recall count distinct same-face target anchors in the ranking. Only the first eight enter the decoder. First-pass found uses legally clamped predictions matched one-to-one on the correct face, independently of opening type.",
        "",
    ]
    rows = []
    for label, result in results.items():
        small = sum((Counter(result["bins"].get(k, {})) for k in SMALL), Counter())
        all_cuts = sum(map(Counter, result["bins"].values()), Counter())
        rows.append(
            [
                label,
                ratio(result["counts"]["exact"], result["counts"]["n"]),
                ratio(small["first_found"], small["n"]),
                ratio(small["top8"], small["n"]),
                ratio(small["top12"], small["n"]),
                ratio(all_cuts["top8"], all_cuts["n"]),
                ratio(all_cuts["top12"], all_cuts["n"]),
            ]
        )
    lines += table(
        [
            "Raw network",
            "Exact",
            "First pass found 4–8 px",
            "Top 8 at 4–8 px",
            "Top 12 at 4–8 px",
            "Top 8 overall",
            "Top 12 overall",
        ],
        rows,
    )
    lines += [
        f"Rule 8 {flag(choice['rule8'])}. T1 gained {choice['exact_gain_pp']:+.2f} points in exact structure and {choice['first_found_gain_pp']:+.2f} points in the small-opening found rate against the three-seed mean. The required gains were 2 and 5 points, respectively.",
        "",
    ]
    run = common.read_unique(root / "models" / (predict.T1 + ".json"))
    predict.load_model(root / "models" / (predict.T1 + ".pt"), predict.T1, "cpu")
    require(run["steps"] > 0, "missing T1 training steps")
    lines += [
        f"T1 used {run['parameters']:,} trainable parameters and {run['peak_reserved_bytes'] / 1e9:.3f} GB peak reserved GPU memory. Across {run['steps']:,} steps its active time was {run['seconds'] / run['steps']:.4f} s/step.",
        "",
    ]
    timing = common.read_unique(root / "local-training" / "continuation-decision.json")
    require(timing == checked_timing(root), "local timing receipt differs from measured pilot")
    if choice["rule9"] is None:
        require(
            timing["skip"] and timing["projected_wall_hours"] > timing["limit_wall_hours"],
            "missing T2 speed decision",
        )
        lines += [
            f"T2 was skipped under the 10-hour local limit. Updates 2–40 took {timing['wall_seconds_per_step']:.3f} wall seconds/step, including thermal pauses, projecting {timing['projected_wall_hours']:.2f} hours. Rule 9 is untested.",
            "",
        ]
    else:
        lines += [
            f"Rule 9 {flag(choice['rule9'])}. Continuing 6001 changed development exact by {choice['longer_exact_gain_pp']:+.2f} points.",
            "",
        ]
    return lines


def calibration_tables(gates, scores, baseline=None):
    names = list(gates)
    require(set(names) == set(scores), "development and confirmation model mismatch")
    lines = [
        "## B1 · Development gates",
        "",
        "Every edit comparison used 1,000 learned drafts from the checkpoint being confirmed. Each cell gives exact gains / losses, one-sided sign-test p, and gate decision. The minimum net gain was five designs.",
        "",
    ]
    edits = {name: g["edit"] for name, g in gates.items()}
    keys = sorted(edits[names[0]]["gates"])

    def edit_cell(e, k):
        v = e["gates"][k]
        return f"{v['gain']}/{v['loss']} · {v['p']:.4g} · {flag(v['passed'])}"

    lines += table(
        ["Edit", *names], [[k, *(edit_cell(e, k) for e in edits.values())] for k in keys]
    )
    lines += [
        "Question cells give complete / returned and complete / withheld, followed by whether the question was enabled. The required difference in completeness was 15 percentage points.",
        "",
    ]

    def question(e, k):
        v = e["question_gates"][k]
        return f"{v['complete']}/{v['returned']} · {v['held_complete']}/{v['held']} · {'on' if k in e['questions'] else 'off'}"

    lines += table(
        ["Question", *names],
        [
            [k, *(question(e, k) for e in edits.values())]
            for k in sorted(edits[names[0]]["question_gates"])
        ],
    )
    lines += [
        "## B3 · Unsupported geometry",
        "",
        "Each screen has a development cutoff fitted on complete, otherwise returnable in-grammar drafts. Each check withholds at most 4% by retaining cases tied at the cutoff. The candidate must catch at least half the wrong development scope returns. S1 divides disagreeing rays by rim pixels, S4 counts disagreeing rays surviving a 2×2 opening, radial measures outline discrepancy in pixels, and wall measures the disagreeing fraction of the two-pixel inner wall band for every drafted mouth, including pockets read as holes or slots.",
        "",
    ]
    rows = []
    for name, g in gates.items():
        out = g["screen"]["scope"]
        for k in scan_screen.CHECKS:
            v = out["candidates"].get(k)
            if v:
                rows.append(
                    [
                        name,
                        k,
                        f"{v['threshold']:.4g}",
                        ratio(v["complete_withheld"], out["calibration_complete"]),
                        ratio(v["caught"], out["scope_wrong"]),
                        flag(v["enabled"]),
                    ]
                )
            else:
                rows.append([name, k, "undefined", "0/0", "undefined", "miss"])
        rows.append(
            [
                name,
                "All enabled checks",
                "per-check",
                ratio(out["combined_complete_withheld"], out["calibration_complete"]),
                ratio(sum(v["caught"] for v in out["classes"].values()), out["scope_wrong"]),
                ", ".join(sorted(out["thresholds"])) or "none",
            ]
        )
    lines += table(
        [
            "Model",
            "Check",
            "Cutoff",
            "Complete returns withheld",
            "Wrong scope returns caught",
            "Enable",
        ],
        rows,
    )
    lines += [
        "The auditor’s fixed exploratory rule (S1 > 0.40 or S4 > 0) was replayed independently of the four development-calibrated gates.",
        "",
    ]
    lines += table(
        [
            "Model",
            "Complete withheld / complete returns",
            "Wrong caught / wrong scope returns",
            "v3-passing scope returns withheld",
        ],
        [
            [
                name,
                ratio(scope["auditor_combo"]["complete_withheld"], scope["calibration_complete"]),
                ratio(scope["auditor_combo"]["caught"], scope["scope_wrong"]),
                scope["auditor_combo"]["geometry_pass_withheld"],
            ]
            for name, g in gates.items()
            for scope in [g["screen"]["scope"]]
        ],
    )
    lines += [
        "Each cell shows development first, then confirmation. For each, the three counts before the arrow are eligible returns, wrong by v3, and wrong caught by scope checks. The two counts after the arrow are actual unconditional returns and wrong unconditional returns. L3 divides wrong unconditional returns by all panel attempts, including interrupted predictions. The confirmation sensitivity table gives the impact of unavailable predictions for each affected class.",
        "",
    ]
    scope_reports = {name: g["screen"]["scope"]["classes"] for name, g in gates.items()}
    keys = sorted(scope_reports[names[0]])
    rows = []
    for p in panel.SCOPE:
        entries = [k for k in keys if k.startswith("dev_" + p + "/")]
        require(entries, "missing development scope classes")
        for group in [None, *entries]:
            testing = p if group is None else group.removeprefix("dev_")
            first = names[0]
            tests = scores[first]["stages"]["final", testing]["n"]
            n = (
                sum(scope_reports[first][c]["attempts"] for c in entries)
                if group is None
                else scope_reports[first][group]["attempts"]
            )
            cells = []
            for name in names:
                dev = (
                    sum((Counter(scope_reports[name][c]) for c in entries), Counter())
                    if group is None
                    else scope_reports[name][group]
                )
                test = scores[name]["stages"]["final", testing]
                require(n == dev["attempts"] and tests == test["n"], "unequal class denominator")
                after_dev = dev["returns"] - dev["caught"] - dev["geometry_pass_withheld"]
                require(
                    test["eligible_wrong"] - test["caught"] == test["wrong"],
                    "wrong routed denominator",
                )
                cells.append(
                    f"{dev['returns']}/{dev['wrong']}/{dev['caught']} → {after_dev}/{dev['wrong'] - dev['caught']} · "
                    f"{test['eligible']}/{test['eligible_wrong']}/{test['caught']} → {test['returned']}/{test['wrong']}"
                )
            rows.append(
                [f"**{p}**" if group is None else testing.split("/", 1)[1], n, tests, *cells]
            )
    lines += table(["Scope panel / class", "Dev n", "Test n", *names], rows)
    lines += [
        "## B4 · Verifier coverage",
        "",
        "Fixed reproduces the previous six-view verifier. Scaled uses the greater of 0.40 mm and the per-view robust noise estimate from adjacent residual differences on flat stock. Offset subtracts up to 0.40 mm of fitted per-view depth bias. Estimates use only the capture and fitted stock. Gate selection requires five more verified percentage points among complete drafts, an equal or smaller wrong-v3 share among all verified drafts, and at least 85% typed completeness among returns.",
        "",
    ]
    rows = []
    for name, g in gates.items():
        s = g["screen"]
        for k in scan_screen.VERIFIERS:
            v = s["verifier"][k]
            rows.append(
                [
                    name,
                    k,
                    ratio(v["verified_complete"], v["complete"]),
                    ratio(v["verified_wrong"], v["verified"]),
                    ratio(v["complete_before_scope"], v["returned_before_scope"]),
                    ratio(v["returned_complete"], v["returned"]),
                    "selected"
                    if k == s["policy"]["verifier"]
                    else ("eligible" if v["gate"] else "off"),
                ]
            )
    lines += table(
        [
            "Model",
            "Verifier",
            "Verified / complete",
            "Wrong v3 / verified",
            "Typed among returns before scope check",
            "Typed among returns after scope check",
            "Decision",
        ],
        rows,
    )
    lines += [
        "On complete development drafts, counts below give the first failing fixed-verifier test in execution order or a pass. Noise and dropout are the applied capture settings and only enter this retrospective breakdown.",
        "",
    ]
    keys = sorted({k for g in gates.values() for k in g["screen"]["first_refusal_on_complete"]})

    def reasons(g, key):
        row = g["screen"]["first_refusal_on_complete"].get(key, {})
        return ", ".join(f"{k} {v}" for k, v in sorted(row.items())) or "0 attempts"

    lines += table(
        ["Applied condition", *names], [[k, *(reasons(g, k) for g in gates.values())] for k in keys]
    )
    lines += [
        "## B6 · Paired numerical diagnostics",
        "",
        "These development comparisons use the same structure-matched fields before and after the numerical changes. Yaw uses degrees, all other fields use mm. A miss exceeds one unit. Cause probes use the supplied coordinate only for diagnosis. Unresolved covers conflicting evidence or a failed probe.",
        "",
    ]
    if baseline is not None:
        require(
            baseline["attempts"] == 1000
            and baseline["model_seed"] == 5900
            and baseline["split"] == "Gen-60 learned development",
            "wrong pre-remedy control",
        )
        lines += [
            f"The pre-remedy control used seed 5900 on 1,000 Gen-60 learned development drafts. {sum(baseline['failures'].values())} baseline fits or diagnostic probes failed. These counts describe the earlier fitter.",
            "",
        ]
        lines += table(
            [
                "Field",
                "Paired n",
                "Misses",
                "Fit rejected",
                "Wrong minimum",
                "Bad start",
                "Not observable",
                "Unresolved",
            ],
            [
                [k, v["n"], v["before"], *(v.get(reason, 0) for reason in REASONS)]
                for k, v in sorted(baseline["fields"].items())
            ],
        )
        lines += [
            "The following pairs use each confirmed model’s own Gen-61 development drafts.",
            "",
        ]
    missed = ", ".join(
        f"{name.rsplit('-', 1)[-1]} {g['diagnostic_failures']}/1000" for name, g in gates.items()
    )
    lines += [f"Interrupted development diagnostic probes by seed were {missed}.", ""]
    rows = []
    for name, g in gates.items():
        for k, f in sorted(g["fields"].items()):
            n = f.get("n", 0)

            def mean(field):
                return f"{f.get(field, 0) / n:.3f}" if n else "undefined"

            rows.append(
                [
                    name,
                    k,
                    n,
                    f.get("unpaired", 0),
                    mean("before_error"),
                    mean("after_error"),
                    f"{f.get('before', 0)} → {f.get('after', 0)}",
                    f"{f.get('fixed', 0)}/{f.get('broke', 0)}",
                    "/".join(str(f.get(c, 0)) for c in REASONS),
                ]
            )
    lines += table(
        [
            "Model",
            "Field",
            "Paired n",
            "Unpaired",
            "Original fitter mean absolute error",
            "Revised fitter mean absolute error",
            "Misses",
            "Fixed/broke",
            "Rejected/minimum/start/unobservable/unresolved",
        ],
        rows,
    )
    return lines


def read_scores(root):
    from scripts import aperture_predict as predict, aperture_study, check_aperture_release

    lock_path = root / "selection.json"
    lock = common.read_unique(lock_path)
    selection = common.digest(lock_path)
    require(set(lock["policies"]) == set(lock["models"]) and lock["models"], "unlocked policy")
    require(len(set(lock["models"].values())) == len(lock["models"]), "repeated checkpoint")
    totals, gates = {}, {}
    require(lock["study"] == aperture_study.source(), "confirmation scorer changed")
    require(
        lock["release"] == check_aperture_release.verify(root), "changed audited training release"
    )
    for split in ("train", "test", "shift"):
        seals = common.read_unique(root / (split + ".json"))
        expected = {detail_panel.key(p, i) for p, i in panel.plan(split)}
        require(
            set(seals) == expected and detail_panel.binding(seals) == lock["panels"][split],
            "changed confirmation panel seal",
        )
        require(
            all(
                common.digest(root / "panel" / (name + ".npz")) == sha
                for name, sha in seals.items()
            ),
            "changed sealed capture",
        )
    for model, weights in lock["models"].items():
        require(
            predict.MODEL.fullmatch(model)
            and weights == common.digest(root / "models" / (model + ".pt")),
            "unlocked model",
        )
        totals[model] = total = accumulator()
        gates[model] = common.read_unique(root / "gates" / (model + ".json"))
        require(
            common.digest(root / "gates" / (model + ".json")) == lock["gates"][model],
            "changed locked gate report",
        )
        gate = gates[model]
        require(
            gate["weights"] == weights and gate["study"] == lock["study"],
            "changed calibration source",
        )
        expected_policy = dict(
            edits=gate["edit"]["edits"],
            questions=gate["edit"]["questions"],
            **gate["screen"]["policy"],
        )
        require(expected_policy == lock["policies"][model], "different development policy")
        for split in ("train", "test", "shift"):
            folder = root / "predictions" / model
            receipt = common.read_unique(folder / (split + ".receipt"))
            seal, proof = predict.authorize(root, split, model, receipt["device"])
            require(
                proof["selection"] == selection
                and receipt
                == dict(**proof, label=model, split=split, panel=detail_panel.binding(seal)),
                "changed prediction receipt",
            )
            require(
                set(seal) == {detail_panel.key(p, i) for p, i in panel.plan(split)},
                "missing confirmed case",
            )

            if split != "train":
                fit_receipt = common.read_unique(root / "fits" / model / (split + ".receipt"))
                require(
                    fit_receipt
                    == dict(
                        **proof,
                        split=split,
                        study=lock["study"],
                        policy=expected_policy,
                        panel=receipt["panel"],
                    ),
                    "changed fit receipt",
                )

            def verified_predictions():
                for (key, sha), pred in zip(
                    seal.items(), predict.full_rows(folder, seal, proof), strict=True
                ):
                    require(pred["panel"] == key.rsplit("-", 1)[0], "wrong prediction panel")
                    if split == "train":
                        c = total["stages"]["raw", "train"]
                        c.update(
                            n=1,
                            exact=pred["raw_score"]["exact"],
                            executable=pred["raw_score"]["executable"],
                            **inference_counts(pred["failure"]),
                        )
                    else:
                        row = common.read_unique(root / "fits" / model / (key + ".json"))
                        require(
                            row["sha"] == sha
                            and row["weights"] == weights
                            and row["panel"] == pred["panel"]
                            and row["selection"] == selection
                            and row["prediction"] == common.digest(folder / (key + ".json"))
                            and row["raw"] == pred["raw_score"]
                            and row["study"] == lock["study"],
                            "different fit input",
                        )
                        accumulate(total, row, inference_failure=pred["failure"])
                    yield pred

            summary = predict.summarize(verified_predictions())
            split_failures = sum(
                total["stages"]["raw", p][kind]
                for p in panel.GROUPS[split]
                for kind in ("interrupted", "other_failures")
            )
            require(
                split_failures == summary["counts"]["inference_failures"]
                and summary == common.read_unique(folder / (split + ".summary")),
                "confirmation summary mismatch",
            )
    return totals, gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--record-t2-timing",
        action="store_true",
        help="freeze the local continuation pilot projection",
    )
    args = parser.parse_args()
    if args.record_t2_timing:
        require(args.output is None, "the timing receipt has a fixed private destination")
        timing = checked_timing(args.root)
        common.freeze(args.root / "local-training/continuation-decision.json", timing)
        print(f"Projected {timing['projected_wall_hours']:.2f} hours; skip={timing['skip']}")
        return
    totals, gates = read_scores(args.root)
    lines = (
        training_tables(args.root)
        + calibration_tables(
            gates, totals, common.read_unique(args.root / "numeric-followup/baseline.json")
        )
        + confirmation_tables(totals)
    )
    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
