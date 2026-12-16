"""Render aggregate reference-study tables from a verified local recount."""

import argparse
from pathlib import Path

from formacad.data import private_io
from scripts import check_dialogue, check_familiar

LABELS = {
    "constant": "Fixed graph",
    "nearest": "Nearest graph",
    "transfer": "Aligned",
    "directed": "Aligned + direction",
    "converted": "Aligned + direction + fit",
    "parser": "Label parser",
    "previous": "Gen-69 raw",
    "previous_review": "Gen-69 review",
    "previous_consensus": "Gen-69 vote",
    "updated_guard": "Gen-69 with new reviewer",
    "no_owner": "Gen-70 without owner",
    "no_issue": "Gen-70 without issue",
    "network": "Gen-70 raw",
    "review": "Gen-70 review",
    "legacy_guard": "Gen-70 with old reviewer",
    "consensus": "Gen-70 vote",
}


def table(header, rows):
    def row(values):
        if len(values) != len(header):
            raise ValueError("incomplete report row")
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([row(header), row(["---"] + ["---:"] * (len(header) - 1)), *map(row, rows)])


def count(item):
    return f"{item['exact']}/{item['n']} ({item['wrong']})"


def interval(item):
    low, high = item["ci"]
    return f"{100 * item['delta']:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]"


def render(stats, summary, supplemental):
    older, newer = stats["vocab"]
    if set(stats["complete"]["arms"]) != set(LABELS) or supplemental["vocab"] != [older, newer]:
        raise ValueError("inconsistent comparison")
    unknown = f"Unknown {older} / {newer}"

    def rate(k):
        s = summary[k]
        return f"{s['prior_unknown'] / s['prior_tokens']:.2%} / {s['unknown'] / s['tokens']:.2%}"

    yield "## Results by method"
    yield (
        "Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs "
        "the exact graph. Withholding is correct on a negative. Raw and individual review "
        "pool three seeds, while each vote returns one decision. Reviewer substitutions "
        "keep the weights, vocabulary and confidence threshold fixed. "
        f"Unknown-token rates use {older} entries for Gen-69 and {newer} for Gen-70. "
        "The six deterministic controls use the Gen-70 input stream without learning a vocabulary."
    )
    for title, groups in [
        (
            "New requests",
            dict(
                plate="Plate",
                ring="Ring",
                planter="Planter",
                shaft="Shaft",
                complete="Complete",
                negative="Negative",
            ),
        ),
        (
            "Matched changes",
            dict(
                ask_omission="Omission",
                ask_conflict="Conflict",
                ask_unsupported="Unsupported",
                omitted_quantity="Quantity removed",
                explicit_length="Explicit insertion",
                ambiguous_length="Unclear length",
            ),
        ),
        (
            "Exposed development requests",
            dict(
                shaft_dialogue="Shafts 67",
                shaft_components="Shafts 68",
                shaft_pairs="Shafts 69",
                dev_complete="All complete",
                dev_negative="All negatives",
            ),
        ),
    ]:
        yield "### " + title
        rows = [[unknown, *map(rate, groups)]]
        for arm, label in LABELS.items():
            rows.append([label, *[count(summary[k]["arms"][arm]) for k in groups]])
        yield table(["Method", *groups.values()], rows)
    yield "### Replication and paired changes"
    yield (
        "The first two count columns give correct decisions by seed. Changes are percentage "
        "points with paired 95% intervals. The last two columns replace the old reviewer "
        "with the new one on the same three predictions at that generation’s threshold."
    )
    rows = []
    for key in ("plate", "ring", "planter", "shaft", "complete", "negative"):
        results = summary[key]
        seeds = [
            ", ".join(map(str, results["arms"][arm]["by_seed"])) for arm in ("previous", "network")
        ]
        changes = [
            interval(results["comparisons"][k])
            for k in (
                "network-previous",
                "consensus-previous_consensus",
                "updated_guard-previous_consensus",
                "consensus-legacy_guard",
            )
        ]
        rows.append([key.capitalize(), rate(key), results["attempts"], *seeds, *changes])
    yield table(
        [
            "Group",
            unknown,
            "Requests",
            "Gen-69 raw",
            "Gen-70 raw",
            "Raw change",
            "Voted change",
            "Reviewer on 69",
            "Reviewer on 70",
        ],
        rows,
    )
    yield "### Component swaps and requests for clarification"
    yield (
        "The wall columns require both exchanged fields in both descriptions and the correct "
        "operation lists. The graph columns require two complete exact drawings. A matched pair "
        "requires an exact draft and a refusal of its negative. A generic refusal earns no "
        "missing-field credit."
    )
    rows = [
        [
            unknown,
            rate("shaft"),
            rate("shaft"),
            rate("planter"),
            rate("planter"),
            rate("complete") + " complete, " + rate("negative") + " negative",
            rate("ask_omission"),
            rate("ask_omission"),
        ]
    ]
    for arm, label in LABELS.items():
        cells = [label]
        for family in ("shaft", "planter"):
            item = stats["twins"][family][arm]
            cells.extend(f"{item[k]}/{item['n']}" for k in ("exchanged", "both"))
        item = stats["complete"]["arms"][arm]
        cells.append(f"{item['pairs']}/{item['n']}")
        item = stats["omissions"]["arms"][arm]
        cells.extend(f"{item[k]}/{item['n']}" for k in ("exact", "wrong"))
        rows.append(cells)
    yield table(
        [
            "Method",
            "Shaft walls",
            "Shaft graphs",
            "Planter side and floor",
            "Planter graphs",
            "Matched pair",
            "Correct field",
            "Wrong field",
        ],
        rows,
    )
    yield "### Familiar vocabulary diagnostic"
    yield (
        f"Vocabulary {older} / {newer}, both 0% unknown. Each pair keeps the quantities "
        "unchanged. A paired success needs both an exact design and rejection of the "
        "unsupported alteration. These requests are separate from the primary comparison."
    )
    rows = []
    for arm, label in LABELS.items():
        if arm in check_familiar.ARMS:
            item = supplemental["groups"]["all"][arm]
            rows.append(
                [label, count(item), f"{item['unsafe']}/{item['n']}", f"{item['both']}/{item['n']}"]
            )
    yield table(["Method", "Complete", "Wrong on unsupported", "Both correct"], rows)
    yield "### Review risk and coverage"
    yield (
        "Conditional error divides all incorrect drafts by all returned drafts. A dash means "
        "none returned. Only the unanimous development curves were eligible for selection. "
        "The alternatives are diagnostic."
    )
    for name, keys, curve in [
        ("Development", ("dev_complete", "dev_negative"), "development_curve"),
        ("Fresh", ("complete", "negative"), "fresh_curve"),
    ]:
        ratio = sum(summary[k]["unknown"] for k in keys) / sum(summary[k]["tokens"] for k in keys)
        yield f"**{name}** · vocabulary {newer} · {ratio:.2%} unknown"
        rows = []
        for r in stats[curve]:
            rows.append(
                [
                    r["votes"],
                    r["threshold"],
                    r["correct"],
                    r["positive_errors"],
                    r["negative_errors"],
                    f"{r['returned']}/{r['n']}",
                    f"{r['coverage']:.2%}",
                    "—" if r["risk"] is None else f"{r['risk']:.2%}",
                ]
            )
        yield table(
            [
                "Votes",
                "Minimum",
                "Correct drafts",
                "Wrong on complete",
                "Wrong on negative",
                "Returned / attempted",
                "Returned fraction",
                "Conditional error",
            ],
            rows,
        )
    yield "### Role assignment with supplied measurements"
    yield (
        "Exact counts include every required value, including any withheld. Bound counts "
        "require matching operations. Mean absolute error is conditional on binding. Lengths "
        "are in millimetres, angles in degrees and counts unitless. Clearance is diametral "
        "for shaft and ring assemblies and radial for saucers."
    )
    yield check_dialogue.dimension_tables(stats, scope=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    stats, summary = check_dialogue.recount(args.root, args.previous, args.models, scope=True)
    extra = private_io.read_unique(args.root / "familiar-summary.json")
    rows = private_io.read_unique(args.root / "familiar-evidence.json")
    if check_familiar.totals(rows) != extra["groups"]:
        raise ValueError("inconsistent supplemental counts")
    print("\n\n".join(render(stats, summary, extra)))


if __name__ == "__main__":
    main()
