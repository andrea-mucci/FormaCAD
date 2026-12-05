"""Train masked Boolean completion from project-generated native hybrid fixtures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import cadquery as cq
import torch
from torch.nn import functional as F

from . import history19 as h
from .organic16_mesh import check


def load_rows(dataset, native):
    seen = set()
    families = {"train": set(), "test": set()}
    rows = []
    for line in dataset.read_text().splitlines():
        item = json.loads(line)
        split = item["split"]
        if split not in families:
            continue
        key = item["id"]
        check(
            item["source"] == "project-authored hybrid generator"
            and re.fullmatch("p[0-9]+", key)
            and key not in seen,
            "expected distinct project fixtures",
        )
        seen.add(key)
        families[split].add(item["family"])
        root = native / key
        result = json.loads((root / "result.json").read_text())
        path = root / "part.FCStd"
        check(
            result["ok"] and result["native_sha256"] == sha256(path.read_bytes()).hexdigest(),
            "unverified native file",
        )
        recipe, ops = h.extract(path)
        rows.append(
            dict(
                id=key,
                family=item["family"],
                split=split,
                recipe=recipe,
                ops=ops,
                checks=result["checks"],
                root=root,
            )
        )
    check(
        all(families.values()) and families["train"].isdisjoint(families["test"]),
        "need disjoint nonempty families",
    )
    return rows


def train(rows):
    torch.manual_seed(19)
    model = h.Predictor()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    tensors = [h.features(h.dimensions(r["recipe"])) for r in rows]
    labels = [torch.tensor([int(k == "fuse") for k in r["ops"]]) for r in rows]
    x = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
    y = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    padding = torch.arange(x.shape[1])[None] >= torch.tensor([len(t) for t in tensors])[:, None]
    for _ in range(15):
        for ids in torch.randperm(len(x)).split(64):
            loss = F.cross_entropy(model(x[ids], padding[ids]).transpose(1, 2), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def verify(row):
    results = []
    used = None
    for case in row["checks"]:
        edits = {"Dimensions.Param_" + k: v for k, v in case["edit"].items()}
        rows = h.dimensions(row["recipe"], edits)
        if used is None:
            actual, used = h.replay(rows, row["prediction"], repair=True)
        else:
            actual, _ = h.replay(rows, used)
        path = row["root"] / case["step"]
        check(
            path.parent == row["root"] and sha256(path.read_bytes()).hexdigest() == case["sha256"],
            "changed reference",
        )
        expected = cq.importers.importStep(str(path)).val()
        error = (actual.cut(expected).Volume() + expected.cut(actual).Volume()) / expected.Volume()
        results.append(
            abs(error) < 1e-6 and math.isclose(actual.Volume(), expected.Volume(), rel_tol=1e-7)
        )
    return dict(id=row["id"], used=used, corrected=used != row["prediction"], matches=results)


def run(dataset, native, out, workers):
    out.mkdir(parents=True)
    rows = load_rows(dataset, native)
    train_rows = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    model = train(train_rows)
    torch.save(dict(model=model.state_dict(), schema="formacad.history19.v1"), out / "model.pt")
    for row in test:
        dims = h.dimensions(row["recipe"])
        row["prediction"] = h.predict(model, dims)
        row["rule"] = [
            "fuse" if t[3] >= dims[0][3] + dims[0][-1] - 1e-7 else "cut" for t in dims[1:]
        ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(verify, test, chunksize=4))
    report = dict(
        scope="Known ordered primitives, bindings and stock. Only cut/fuse labels hidden. Test families excluded from fitting. Replay uses the same choices after parameter changes.",
        train=len(train_rows),
        test=len(test),
        test_families=len({x["family"] for x in test}),
        parameters=sum(p.numel() for p in model.parameters()),
        operations=sum(len(x["ops"]) for x in test),
        correct_operations=sum(
            a == b for x in test for a, b in zip(x["prediction"], x["ops"], strict=True)
        ),
        exact=sum(x["prediction"] == x["ops"] for x in test),
        height_rule_exact=sum(x["rule"] == x["ops"] for x in test),
        always_cut_exact=sum(set(x["ops"]) == {"cut"} for x in test),
        corrected=sum(x["corrected"] for x in checked),
        after_repair_exact=sum(x["ops"] == y["used"] for x, y in zip(test, checked, strict=True)),
        states=sum(len(x["matches"]) for x in checked),
        matched_states=sum(sum(x["matches"]) for x in checked),
    )
    (out / "checks.json").write_text(json.dumps(checked, indent=2))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    a = parser.parse_args()
    torch.set_num_threads(1)
    print(run(a.requests, a.native, a.output, a.workers))
