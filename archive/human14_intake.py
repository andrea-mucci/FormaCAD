"""Validate paired private descriptions, train locally and score both phrasings."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from . import human7_intake as keys, human8_intake as overlap, human9_intake as scoring
from . import human14_cards as cards, model10, model14, model14_train
from .hybrid_native import require


def corpora():
    public = []
    for name in ("gen13/wording", "gen13/language_combined"):
        rows = json.loads((cards.ROOT / "results" / (name + ".json")).read_text())["rows"]
        public.extend(row for row in rows if row.get("text"))
    fresh = json.loads((cards.ROOT / "results/gen14/language_inputs.json").read_text())
    require(
        isinstance(fresh, list) and fresh and all(r.get("text") for r in fresh),
        "Missing Gen-14 challenge descriptions",
    )
    public.extend(fresh)
    return public, list(model14_train.training())


def checksum(row):
    return cards.digest([row[k] for k in ("design_sha256", "author", *cards.MODES)])


def submission(record, split):
    expected = {
        "schema",
        "layout",
        "split",
        "design_sha256",
        "author",
        "response_sha256",
        *cards.FLAGS,
        *cards.MODES,
    }
    require(
        isinstance(record, dict) and set(record) == expected and record["schema"] == cards.SCHEMA,
        "Expected one original Gen-14 card.",
    )
    require(all(record[k] is True for k in cards.FLAGS), "Confirm consent, authorship and rights.")
    card = next((c for c in cards.cards() if c["layout"] == record["layout"]), None)
    require(
        card
        and split == card["split"] == record["split"]
        and record["design_sha256"] == cards.identity(card),
        "Respect the assigned card and split.",
    )
    author = record["author"]
    require(
        isinstance(author, str) and re.fullmatch("[A-Za-z0-9_-]{2,40}", author),
        "Use the assigned anonymous writer code.",
    )
    rows = []
    for mode in cards.MODES:
        text = record[mode]
        require(
            isinstance(text, str)
            and 5 <= len(text.strip())
            and len(text) <= 3000
            and keys.wording(text)
            and not re.search(r"@|https?://|[\x00-\x08\x0b\x0c\x0e-\x1f]", text, re.I),
            "Supply a description without contact details.",
        )
        rows.append(
            dict(
                text=text,
                request=card["request"],
                layout=card["layout"],
                writer=author.lower(),
                mode=mode,
            )
        )
    require(
        checksum(record) == record["response_sha256"],
        "Response changed. Recover the original download.",
    )
    require(
        keys.wording(rows[0]["text"]) != keys.wording(rows[1]["text"]),
        "Both requests have the same wording.",
    )
    return rows


def spans(row, marked):
    require(isinstance(marked, str), "Mark the training description.")
    raw = ""
    marks = {}
    start = 0
    for m in re.finditer(r"\[\[(\w+):(.+?)\]\]", marked, re.S):
        key, value = m.groups()
        require(key not in marks, "Mark each field once.")
        raw += marked[start : m.start()]
        marks[key] = [len(raw), len(raw) + len(value)]
        raw += value
        start = m.end()
    require(raw + marked[start:] == row["text"], "Preserve the exact submitted wording.")
    q = row["request"]
    expected = {
        "plate",
        *(f"f{i + 1}" for i in range(len(q["features"]))),
        *q["parameters"],
        *q["relations"],
    }
    require(set(marks) == expected, "Mark the plate, features, dimensions and links.")
    ts = model14.scan(row["text"])
    units = model10.units(ts)
    indices = {tuple(t[:2]): i for i, t in enumerate(ts)}
    for key in q["parameters"]:
        index = indices.get(tuple(marks[key]))
        require(index in units, "Mark each signed measurement with a recognized unit in context.")
        marks[key] = dict(value=marks[key], unit=list(ts[units[index]][:2]))
    for key in q["relations"]:
        marks[key] = dict(link=marks[key])
    require(
        model14.validate_labels(row | dict(spans=marks)) == marks,
        "Check complete tokens, unit spans and link sources.",
    )
    return marks


def read(path):
    require(path.stat().st_size <= 128000, "Expect one card or sheet per file.")
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=keys.unique_object)


def sheet(response, output):
    source = read(response)
    rows = submission(source, "train")
    labels = {r["mode"]: dict(marked=r["text"], exclude=None) for r in rows}
    with output.open("x", encoding="utf8") as stream:
        stream.write(
            json.dumps(dict(submission=source, reviewed=False, labels=labels), ensure_ascii=False)
            + "\n"
        )
    return rows[0]["request"]


def words(row):
    return tuple(t.word for t in model14.scan(row["text"]))


def collect(train, test, *, evaluation_only=False):
    public, synthetic = corpora()
    seen = {keys.wording(r["text"]) for r in [*public, *synthetic]}
    graphs = {keys.graph_key(r["request"]) for r in [*public, *synthetic] if r.get("request")}
    owners = {}
    pairs = set()
    fitted, held = [], []
    excluded = Counter()
    for split, paths in (("train", train), ("test", test)):
        for path in paths:
            record = read(path)
            if split == "train":
                require(
                    isinstance(record, dict)
                    and set(record) == {"submission", "reviewed", "labels"}
                    and record["reviewed"] is True
                    and isinstance(record["labels"], dict)
                    and set(record["labels"]) == set(cards.MODES),
                    "Review both training annotations.",
                )
                source = record["submission"]
            else:
                source = record
            rows = submission(source, split)
            r = rows[0]
            pair = r["writer"], r["layout"]
            require(pair not in pairs, "Repeated writer and card.")
            pairs.add(pair)
            q = r["request"]
            require(keys.graph_key(q) not in graphs, "Collection repeats a public graph.")
            for tag in (
                ("writer", r["writer"]),
                ("layout", r["layout"]),
                ("order", keys.order(q)),
                ("graph", keys.graph_key(q)),
            ):
                require(owners.setdefault(tag, split) == split, "Writer or design crosses splits.")
            for row in rows:
                key = keys.wording(row["text"])
                require(key not in seen, "Repeated or public wording.")
                seen.add(key)
                if split == "test":
                    held.append(row)
                    continue
                label = record["labels"][row["mode"]]
                require(
                    isinstance(label, dict) and set(label) == {"marked", "exclude"},
                    "Expected a marked description or exclusion.",
                )
                if label["exclude"] is not None:
                    require(
                        label["exclude"] in ("incomplete", "unsupported", "ambiguous")
                        and label["marked"] == row["text"],
                        "Keep excluded wording intact and record a reason.",
                    )
                    excluded[label["exclude"]] += 1
                else:
                    fitted.append(row | dict(spans=spans(row, label["marked"])))
    require(
        (evaluation_only or fitted) and held,
        "Supply training annotations and independent evaluation pairs.",
    )
    overlap.check_inputs([words(r) for r in synthetic], fitted, held, words)
    return fitted, held, dict(excluded)


def order_changes(rows):
    """Measure dimension ordering only where both training descriptions have labels."""
    pairs = {}
    for row in rows:
        groups = {}
        for key, span in row["spans"].items():
            if isinstance(span, dict):
                start = span.get("value", span.get("link"))[0]
                owner = key.split("_")[0] if "_" in key else "stock"
                groups.setdefault(owner, []).append((start, key))
        order = {k: tuple(name for _, name in sorted(fields)) for k, fields in groups.items()}
        pairs.setdefault((row["writer"], row["layout"]), {})[row["mode"]] = order
    counts = dict(complete_pairs=0, changed_stock=0, changed_any_feature=0, changed_both=0)
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        first, second = (pair[k] for k in cards.MODES)
        stock = first["stock"] != second["stock"]
        feature = any(first[k] != second[k] for k in first if k != "stock")
        counts["complete_pairs"] += 1
        counts["changed_stock"] += stock
        counts["changed_any_feature"] += feature
        counts["changed_both"] += stock and feature
    return counts


def paired(rows, refs, path):
    scores = {}
    flags = {}
    for mode in cards.MODES:
        batch = [(r, refs[r["layout"]]) for r in rows if r["mode"] == mode]
        scores[mode], flags[mode] = scoring.score(
            [r for r, _ in batch], [ref for _, ref in batch], path, model14
        )
    states = [int(a) * 2 + int(b) for a, b in zip(*flags.values(), strict=True)]
    scores["pairs"] = {
        name: states.count(i)
        for i, name in enumerate(("neither", "reordered_only", "natural_only", "both"))
    }
    return scores, states


def compare(train, test, *, output=None, reviewed=False, evaluation_only=False):
    require(
        not evaluation_only or (not train and output is None), "Evaluation only accepts test files."
    )
    require(
        output is None or reviewed is True, "Review consent and split assignments before training."
    )
    fitted, held, excluded = collect(train, test, evaluation_only=evaluation_only)
    refs = {
        key: scoring.reference(q) for key, q in {r["layout"]: r["request"] for r in held}.items()
    }
    report = dict(
        scope="Private paired study. Keep submissions and weights private.",
        train=scoring.counts(fitted),
        annotated_order_changes=order_changes(fitted),
        excluded=excluded,
        test=scoring.counts(held),
    )
    if evaluation_only:
        model14.load()
        report["baseline"], _ = paired(held, refs, model14.WEIGHTS)
    if output is None:
        return report
    model14.load()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    checkpoint = output / model14.WEIGHTS.name
    report["before"], before = paired(held, refs, model14.WEIGHTS)
    extra = [{k: r[k] for k in ("text", "request", "spans")} for r in fitted]
    model14_train.train(checkpoint, extra=extra)
    model14.load(checkpoint)
    report["after"], after = paired(held, refs, checkpoint)
    report["gained_both"] = sum(a != 3 and b == 3 for a, b in zip(before, after, strict=True))
    report["lost_both"] = sum(a == 3 and b != 3 for a, b in zip(before, after, strict=True))
    (output / "aggregate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    start = sub.add_parser("sheet")
    start.add_argument("response", type=Path)
    start.add_argument("output", type=Path)
    baseline = sub.add_parser("evaluate")
    baseline.add_argument("--test", type=Path, nargs="+", required=True)
    baseline.set_defaults(train=[], evaluation_only=True)
    score = sub.add_parser("compare")
    score.add_argument("--train", type=Path, nargs="+", required=True)
    score.add_argument("--test", type=Path, nargs="+", required=True)
    score.add_argument("--reviewed", action="store_true")
    score.add_argument("--output", type=Path)
    args = vars(p.parse_args())
    action = args.pop("action")
    try:
        print(json.dumps((sheet if action == "sheet" else compare)(**args), indent=2))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
