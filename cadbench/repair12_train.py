"""Generate checked correction labels and fit a small neural feasibility scorer."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch

from . import repair12 as m, repair12_data as data
from .hybrid_native import graph_digest, require


def collect(path, jobs):
    with path.open("x") as f, ProcessPoolExecutor(max_workers=jobs) as pool:
        for group in pool.map(data.labels, data.cases(True)):
            print(json.dumps(group, allow_nan=False), file=f, flush=True)


def fit(path, output):
    groups = [json.loads(line) for line in path.read_text().splitlines()]
    require([g["case"] for g in groups] == list(data.cases(True)), "Incomplete training cases.")
    rows = [r for g in groups for r in g["rows"]]
    torch.set_num_threads(1)
    torch.manual_seed(12033)
    net = m.network()
    x = torch.tensor([r["x"] for r in rows])
    y = torch.tensor([float(r["ok"]) for r in rows])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(80):
        for idx in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x[idx]).flatten(), y[idx]
            )
            loss.backward()
            optimizer.step()
    training = dict(
        designs=len(groups),
        labels=len(rows),
        stages=dict(Counter(r["stage"] for r in rows)),
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=graph_digest(groups),
    )
    with output.open("xb") as f:
        torch.save(dict(state=net.state_dict(), fields=m.FIELDS, training=training), f)
    print(json.dumps(training, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--reuse-labels", action="store_true")
    a = p.parse_args()
    if not a.reuse_labels:
        collect(a.labels, a.jobs)
    fit(a.labels, a.output)
