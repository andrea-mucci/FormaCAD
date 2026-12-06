"""Compare edit readers on replayed scripts, independent branches and memory substitutions."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import (
    affine,
    dialog10,
    dialog10_eval as old,
    dialog11,
    dialog11_cases as cases,
    edit11,
    edit11_train,
    example9,
)
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
CASES_SHA = "ca74860593831d5bbf31f072b2edd76bc2640b0075c9f7d6e4e03a69b4167df1"


def scripts():
    results = []
    for name, initial, turns, probes in old.scripts():
        states = [engine.start(initial) for engine in (dialog10, dialog11)]
        expected = initial
        undo = []
        rows = []
        for text, target in turns:
            status = target
            if isinstance(target, tuple):
                status = "applied"
                undo.append(expected)
                expected = old.expected_change(expected, *target)
            elif isinstance(target, list):
                status = "ask"
            elif target == "undone":
                expected = undo.pop()
            row = dict(text=text, expected=target)
            for i, engine in enumerate((dialog10, dialog11)):
                state = states[i] = engine.turn(states[i], text)
                correct = state["status"] == status and state["request"] == expected
                if status == "ask":
                    correct = correct and state["pending"]["choices"] == target
                row["gen" + str(10 + i)] = dict(correct=correct, **state["history"][-1])
            rows.append(row)
        checks = []
        for edit in [{}, *probes]:
            flat = expected | dict(parameters=affine.expand_parameters(expected, edit), edits=[])
            flat.pop("relations", None)
            ref = old.geometry.oracle(flat, {})
            pair = []
            for state in states:
                graph = old.geometry.compile_graph(state["request"])
                pair.append(old.compare_shapes(old.build(graph, edit or None)[0], ref)["ok"])
            checks.append(dict(edit=edit, gen10=pair[0], gen11=pair[1]))
        results.append(dict(name=name, turns=rows, checks=checks))
    summary = {}
    for version in ("gen10", "gen11"):
        summary[version] = dict(
            correct=sum(r[version]["correct"] for s in results for r in s["turns"]),
            solids=sum(r[version] for s in results for r in s["checks"]),
        )
    return dict(
        turns=sum(len(s["turns"]) for s in results),
        solids=sum(len(s["checks"]) for s in results),
        rows=results,
        **summary,
    )


def branch(engine, state, text, target):
    after = engine.turn(state, text)
    expected = state["request"]
    status = target
    if isinstance(target, (tuple, list)):
        status = "applied"
        expected = old.expected_change(expected, *target)
    exact = after["status"] == status and after["request"] == expected
    if status == "ask":
        exact = exact and after["pending"]["choices"] == ["f1_diameter", "f3_diameter"]
    # An exact accepted graph was already rebuilt against an independent solid by dialog10.
    return after["history"][-1] | dict(
        exact=exact, wrong_applied=after["status"] == "applied" and not exact
    )


def summarize(rows):
    result = dict(
        n=len(rows),
        overlap=dict(Counter(r["overlap"] for r in rows)),
        valid=sum(isinstance(r["target"], (tuple, list)) for r in rows),
        rows=rows,
    )
    for v in ("gen10", "gen11"):
        result[v] = dict(
            correct=sum(r[v]["exact"] for r in rows),
            edits=sum(r[v]["exact"] and r[v]["status"] == "applied" for r in rows),
            wrong_applied=sum(r[v]["wrong_applied"] for r in rows),
            outcomes=dict(Counter(r[v]["status"] for r in rows)),
            routes=dict(Counter(r[v].get("route", "grammar") for r in rows)),
        )
    return result


def overlap(state, text, seen, phrases):
    try:
        words, _, _ = edit11.tokenize(text, state["request"])
    except ValueError:
        return "not_tokenized"
    fields = {key: field for _, _, field, key in dialog10.fields(state["request"]) if key}
    memory = [fields.get(k, "none") for k in edit11.memory(state)]
    if tuple(edit11.sequence(memory, words)) in seen:
        return "same_input"
    return "same_phrase" if tuple(words) in phrases else "new_phrase"


def branches(groups):
    rows = []
    seen = {tuple(tokens) for tokens, _ in edit11_train.rows(edit11_train.SEED, 12000)}
    phrases = {t[9:] for t in seen}
    for prefix, items in groups:
        contexts = []
        for engine in (dialog10, dialog11):
            state = engine.start(example9.target())
            for text in prefix:
                state = engine.turn(state, text)
                require(state["status"] in ("applied", "undone"), "Invalid context")
            contexts.append((engine, state))
        require(contexts[0][1]["request"] == contexts[1][1]["request"], "Different context")
        for text, target in items:
            if isinstance(target, (tuple, list)):
                expected = old.expected_change(contexts[0][1]["request"], *target)
                dialog10.validate(expected)
            answers = {
                f"gen{10 + i}": branch(engine, state, text, target)
                for i, (engine, state) in enumerate(contexts)
            }
            rows.append(
                dict(
                    context=prefix,
                    text=text,
                    target=target,
                    overlap=overlap(contexts[1][1], text, seen, phrases),
                    **answers,
                )
            )
    return summarize(rows)


@torch.inference_mode()
def diagnostic():
    """Test raw heads with and without useful memory, before lexical or geometry guards."""
    net, vocab = edit11.load()
    train = edit11_train.rows(edit11_train.SEED, 12000)
    info = torch.load(edit11.WEIGHTS, map_location="cpu", weights_only=True)
    require(edit11_train.fingerprint(train) == info["training_sha256"], "Training inputs changed")
    seen = {tuple(tokens) for tokens, _ in train}
    samples = []
    for tokens, label in edit11_train.rows(11944, 4096):
        if tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        if any(w not in vocab for w in tokens):
            continue
        samples.append((tokens, label))
        if len(samples) == 512:
            break
    require(len(samples) == 512, "Insufficient probes")

    def score(mask):
        x = []
        for tokens, _ in samples:
            t = list(tokens)
            if mask:
                t[2] = t[4] = "none"
            x.append(torch.tensor([vocab[w] for w in t]))
        y = torch.tensor([label for _, label in samples])
        outputs = []
        for batch in torch.nn.utils.rnn.pad_sequence(x, batch_first=True).split(64):
            outputs.append(torch.stack([head.argmax(1) for head in net(batch)], 1))
        correct = torch.cat(outputs) == y
        repeat = torch.tensor(
            [
                label[1] < 2
                and label[0] != 3
                and not set(t[9:]) & set(edit11.FIELDS)
                and not set(t[9:]) & set(edit11.DIRECTIONS)
                for t, label in samples
            ]
        )
        return dict(
            action=int(correct[:, 0].sum()),
            reference=int(correct[:, 1].sum()),
            field=int(correct[:, 2].sum()),
            all_heads=int(correct.all(1).sum()),
            implicit_count=int(repeat.sum()),
            implicit_field=int(correct[repeat, 2].sum()),
        )

    return (
        dict(
            n=512,
            inputs_sha256=edit11_train.fingerprint(samples),
            full=score(False),
            masked=score(True),
        ),
        dict(
            parameters=sum(p.numel() for p in net.parameters()),
            weights_sha256=sha256(edit11.WEIGHTS.read_bytes()).hexdigest(),
            **{k: info[k] for k in ("n", "seed", "losses", "training_sha256")},
        ),
    )


def run():
    torch.set_num_threads(1)
    require(
        sha256(Path(cases.__file__).read_bytes()).hexdigest() == CASES_SHA, "Changed branch prompts"
    )
    prior = json.loads((ROOT / "results/gen10/dialog.json").read_text())
    paraphrases = prior["paraphrases"]
    known = branches(
        [([paraphrases["context"]], [(r["text"], r["target"]) for r in paraphrases["rows"]])]
    )
    require(
        all(
            r["gen10"]["exact"] == before["exact"] and r["gen10"]["status"] == before["status"]
            for r, before in zip(known["rows"], paraphrases["rows"], strict=True)
        ),
        "Gen-10 phrasing baseline changed",
    )
    legacy = scripts()
    require(
        legacy["gen10"] == dict(correct=prior["correct"], solids=prior["matching"]),
        "Gen-10 scripts changed",
    )
    memory, training = diagnostic()
    return dict(
        scope="AI-written development cases on reviewed graphs. Synthetic training and raw memory probes.",
        cases_sha256=CASES_SHA,
        training=training,
        memory=memory,
        legacy=legacy,
        paraphrases=known,
        branches=branches(cases.GROUPS),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
