"""Separate held-out synthetic edit decisions from private language diagnostics."""

import argparse
import os
from pathlib import Path
import torch
from . import geometry21_data as data, language21_train, unified22 as u, unified22_train as train
from . import loft19
from .organic16 import write
from .organic16_mesh import targets, check


def summarize(rows):
    count = len(rows)
    expected = sum(r["target"] != "ask" for r in rows)
    return dict(
        trials=count,
        edits=expected,
        ask_expected=count - expected,
        intent_correct=sum(r["intent_correct"] for r in rows),
        action_correct=sum(r["correct"] for r in rows),
        edit_action_correct=sum(r["correct"] and r["target"] != "ask" for r in rows),
        proposed_correct=sum(r["automatic"] and r["correct"] for r in rows),
        proposed_wrong=sum(r["automatic"] and not r["correct"] for r in rows),
        correct_scale_requests=sum(r["scale"] and r["correct"] for r in rows),
        asked_for_scale=sum(r["scale"] for r in rows),
        appropriate_abstentions=sum(not r["automatic"] and r["target"] == "ask" for r in rows),
    )


@torch.inference_mode()
def evaluate(model, observations, phrases, mode):
    recipe, source, arrays = observations
    loft19.validate(recipe)
    modalities = (mode,) if mode in ("points", "views") else ("points", "views")
    x, m, _ = u.g.observe(arrays, modalities)
    words = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(u.encode(text)) for text, _ in phrases], batch_first=True
    )
    if mode == "no_geometry":
        m[:] = False
    if mode == "no_text":
        words.zero_()
    n = len(phrases)
    op, _, _, action, intent = model(
        torch.from_numpy(x).expand(n, -1, -1, -1), torch.from_numpy(m).expand(n, -1), words
    )
    rows = []
    for i, (text, request) in enumerate(phrases):
        target = u.resolve(source, request)
        probabilities = [v[i].softmax(0) for v in (op, action, intent)]
        if mode.startswith("no_"):
            # Guard rules can see the original recipe and instruction. Never
            # include them in the missing-input diagnostic.
            decision = dict(
                predicted=u.LABELS[int(action[i].argmax())],
                intent=u.INTENTS[int(intent[i].argmax())],
                action=None,
                target=None,
            )
        else:
            decision = u._decide_validated(recipe, text, probabilities)
        automatic = decision["action"] == "propose"
        rows.append(
            dict(
                decision=decision,
                target=target,
                toggle=request == "toggle" and source in ("cavity", "through"),
                intent_correct=decision["intent"] == request,
                correct=decision["predicted"] == target,
                automatic=automatic,
                scale=not automatic and decision["target"] is not None,
            )
        )
    return rows


def agreement(batches):
    totals = dict(
        models=len(batches),
        trials=0,
        edits=0,
        proposed_correct=0,
        proposed_wrong=0,
        asked=0,
        disagreements=0,
        asked_for_scale=0,
        correct_scale_requests=0,
    )
    for group in zip(*batches, strict=True):
        expected = group[0]["target"]
        check(all(r["target"] == expected for r in group), "misaligned requests")
        vote = u.consensus([r["decision"] for r in group])
        totals["trials"] += 1
        totals["edits"] += int(expected != "ask")
        totals["disagreements"] += int(not vote.get("unanimous", True))
        if vote["action"] == "propose":
            totals["proposed_correct" if vote["target"] == expected else "proposed_wrong"] += 1
        else:
            totals["asked"] += 1
            if vote["target"] is not None:
                totals["asked_for_scale"] += 1
                totals["correct_scale_requests"] += int(vote["target"] == expected)
    return totals


def synthetic(models, count):
    phrases = [(t, k) for k, bank in train.PROBES.items() for t in bank]
    modes = ("both", "points", "views", "no_geometry", "no_text")
    scores = {name: {m: [] for m in modes} for name in models}
    for i in range(count):
        recipe, label, arrays = data.example(i, test=True)
        for name, model in models.items():
            for mode in modes:
                scores[name][mode].extend(
                    evaluate(model, (recipe, label["operation"], arrays), phrases, mode)
                )
    result = {}
    for name, methods in scores.items():
        result[name] = {}
        for mode, rows in methods.items():
            totals = summarize(rows)
            toggles = [r for r in rows if r["toggle"]]
            totals.update(
                toggle_trials=len(toggles), toggle_correct=sum(r["correct"] for r in toggles)
            )
            if mode.startswith("no_"):
                for key in (
                    "proposed_correct",
                    "proposed_wrong",
                    "correct_scale_requests",
                    "asked_for_scale",
                    "appropriate_abstentions",
                ):
                    totals.pop(key)
            result[name][mode] = totals
    return dict(
        scope="Held-out synthetic instructions crossed with held-out generated designs. Action means target state or ask. Guarded proposals use known source recipes and no supplied scale. Decisions only, without CAD execution. Missing inputs measure raw neural outputs only.",
        consensus=agreement([v["both"] for v in scores.values()]),
        designs=count,
        phrases=len(phrases),
        models=result,
    )


def private(models, path):
    examples = []
    for r in language21_train.reviewed(path):
        _, arrays = targets(data.mesh(r["before"]))
        examples.append(((r["before"], r["source_operation"], arrays), [(r["text"], r["target"])]))
    result = {}
    batches = []
    for name, model in models.items():
        rows = [evaluate(model, obs, phrases, "both")[0] for obs, phrases in examples]
        batches.append(rows)
        result[name] = summarize(rows)
    return dict(
        consensus=agreement(batches),
        scope="Local diagnostic on previously reviewed training cards. No human wording in this checkpoint fit. Known before recipes supply sampled geometry. Decisions only. These examples are familiar to the project and do not measure independent writers.",
        models=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, nargs="+", required=True)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--review", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    check(
        1 <= a.count <= 600 and len({w.stem for w in a.weights}) == len(a.weights),
        "invalid count or duplicate checkpoint names",
    )
    a.output.mkdir(parents=True)
    models = {w.stem: u.load(w) for w in a.weights}
    if a.review:
        write(a.output / "private.json", private(models, a.review))
    write(a.output / "synthetic.json", synthetic(models, a.count))


if __name__ == "__main__":
    main()
