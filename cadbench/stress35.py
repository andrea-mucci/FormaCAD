"""Enumerate plate format bundles and outages independently of the planner's search."""

import argparse
from collections import Counter
from itertools import combinations
import os
from pathlib import Path

import torch

from . import planner35 as p, tools34 as t


def subsets(items, low, high):
    for n in range(low, high + 1):
        yield from combinations(items, n)


def feasible(need, active, budget):
    return [
        group
        for group in subsets(sorted(active), 1, budget)
        if set(need) <= set.union(*(p.CAP[k] for k in group))
    ]


def audit(model, outage):
    stats = Counter()
    formats = sorted(set.union(*p.CAP.values()))
    plate = dict(width=85, length=40, thickness=3, diameter=11)
    for active in subsets(tuple(t.FILES), 0, 5):
        for need in subsets(formats, 1, 3):
            s = p.prepare(dict(plate=plate, need=list(need), available=list(active)))
            stats["tasks"] += 1
            possible = feasible(need, active, 2)
            h = []
            chosen = []
            while True:
                pick = p.choose(model, s, h)
                a = pick["action"]
                stats["mask_changes"] += int(a != pick["raw"])
                if not h:
                    stats["raw_invalid_first"] += int(
                        not any(
                            pick["raw"] in group and p.CAP[pick["raw"]] & set(need)
                            for group in possible
                        )
                        if possible
                        else pick["raw"] != "stop"
                    )
                if a not in p.TOOLS:
                    break
                if a not in s["active"] or len(h) >= 2:
                    raise AssertionError("unavailable or over budget")
                chosen.append(a)
                if outage and not h:
                    h.append("execution_error")
                    s["active"].remove(a)
                    possible = feasible(need, s["active"], 1)
                else:
                    h.append("passed")
                    s["need"] -= p.CAP[a]
            if a == "accept" and (s["need"] or not possible):
                raise AssertionError("incomplete bundle")
            stats["feasible"] += bool(possible)
            stats["completed"] += a == "accept"
            stats["correct_stop"] += not possible and a == "stop"
            if possible and not outage:

                def cost(group):
                    return len(group), sum(p.COST[k] for k in group)

                stats["minimum_calls_then_cost"] += a == "accept" and cost(chosen) == min(
                    map(cost, possible)
                )
    return dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    rows = []
    for path in [None, *args.models]:
        model = p.load(path) if path else None
        rows.append(
            dict(
                model=t.digest(path) if path else "fixed",
                clean=audit(model, False),
                outage=audit(model, True),
            )
        )
    t.save(args.output, rows)
    print(rows)


if __name__ == "__main__":
    main()
