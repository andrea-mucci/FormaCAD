"""Measure historical terminology transfer and the two parts of pointer attention."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from . import bench9, human7_joint as joint, human9, model9
from .hybrid_native import require


class Classifier(joint.Classifier):
    """Use the same spelling adapter, labels and split as the Gen-7 experiment."""

    def forward(self, ids, spelling, lengths):
        p = self.program
        # Fixed right context keeps convolution boundary effects independent of batch mates.
        width = joint.w.LIMIT
        x = p.embed(ids) + self.adapter(spelling)
        x = F.pad(x, (0, 0, 0, width - x.shape[1]))
        pad = torch.arange(width)[None, :] >= lengths[:, None]
        x = x + p.local(x.transpose(1, 2)).transpose(1, 2)
        x = p.encoder(x, src_key_padding_mask=pad)
        return self.out(x.masked_fill(pad[:, :, None], 0).sum(1) / lengths[:, None])


def ablate(base, component):
    """Remove one additive score term at inference. Leave all masks and checks intact."""
    net = deepcopy(base)
    layer = {"content": net.query, "proximity": net.bias}[component]
    with torch.no_grad():
        for param in layer.parameters():
            param.zero_()
    return net


def measure(path, cases):
    """Standalone graph agreement before solid checks. Include every refusal."""
    groups = {}
    outcomes = []
    for r in cases:
        group = groups.setdefault(r["suite"], Counter())
        expected = r["request"]
        try:
            actual = model9.predict(r["text"], path)["request"]
        except ValueError:
            actual = None
        outcome = (
            ("blocked" if actual is None else "returned_control")
            if expected is None
            else ("missed" if actual is None else "exact" if actual == expected else "wrong")
        )
        outcomes.append(outcome)
        group["n"] += 1
        group[outcome] += 1
        if expected is not None:
            refs = expected.get("relations", {})
            predicted = (actual or {}).get("relations", {})
            group["links"] += len(refs)
            group["correct_links"] += sum(predicted.get(k) == v for k, v in refs.items())
            group["predicted_links"] += len(predicted)
    return dict(groups=groups, outcomes=outcomes)


def experiment(rows, cases, path=model9.WEIGHTS):
    torch.set_num_threads(1)
    base, vocab = model9.load(path)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] != "train"]
    require(train and test, "Need training and independent terminology examples")
    original = torch.load(path, map_location="cpu", weights_only=True)
    report = dict(
        weights_sha256=bench9.base.b.digest(path),
        terminology_manifest=bench9.base.b.digest(human9.OUT),
        inputs_sha256=bench9.base.b.fingerprint(cases),
        train=len(train),
        test=len(test),
        epochs=joint.EPOCHS,
        original=measure(path, cases),
        removed={},
        transfer=[],
    )
    with TemporaryDirectory() as tmp:

        def evaluate(net, name):
            trial = Path(tmp) / (name + ".pt")
            torch.save(original | dict(state=net.state_dict()), trial)
            return measure(trial, cases)

        for component in ("content", "proximity"):
            report["removed"][component] = evaluate(ablate(base, component), component)
        for seed in joint.SEEDS:
            for update in (False, True):
                net = joint.fit(base, vocab, train, seed, update, classifier=Classifier)
                scores = joint.classify(net, vocab, test)
                after = evaluate(net.program, f"{seed}-{update}")
                require(update or after == report["original"], "Frozen program changed")
                report["transfer"].append(
                    dict(seed=seed, update=update, language=scores, after=after)
                )
    model9.load.cache_clear()
    return report


if __name__ == "__main__":
    from . import wording9

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--freecad", type=Path, required=True)
    p.add_argument("--occt", type=Path, required=True)
    a = p.parse_args()
    report = experiment(human9.corpus(a.repo, a.freecad, a.occt), list(wording9.inputs()))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
