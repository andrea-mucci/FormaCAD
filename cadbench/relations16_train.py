"""Synthetic graph-only training and evaluation for geometry-informed review ranking."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

import torch
from torch.nn.functional import cross_entropy

from . import relations16 as m

SEED = 1619
REPORT = m.ROOT / "results/gen16/relations.json"


def layouts(n, held=False):
    """Generate mini assemblies of disjoint cuts and pads in a 2D grid.

    The hidden label generator sometimes shares a driving dimension and
    sometimes only copies its nominal value. Mention order is randomized.
    """
    r = Random(SEED + int(held))
    for _ in range(n):
        pitch = r.randint(38, 51) if not held else r.randint(54, 68)
        size = r.randint(3, 7) if not held else r.randint(4, 8)
        gx, gy = r.sample(range(-2, 3), 2)
        dx, dy = [r.randint(-7, 7) for _ in range(2)]
        horizontal = r.random() < 0.6
        cells = [(gx, gy), (gx + 1, gy)] if horizontal else [(gx, gy), (gx, gy + 1)]
        cells += r.sample(
            [(u, v) for u in range(-3, 4) for v in range(-3, 4) if (u, v) not in cells], size - 2
        )
        kinds = ["boss", "pocket", "hole", "rectangle", "slot_x", "slot_y"]
        mode = r.choice(
            ["group", "alignment", "size", "alignment", "size", "ambiguous", "independent"]
        )
        kind = r.choice(kinds)
        other = kind if mode in ("group", "size") or r.random() < 0.5 else r.choice(kinds)
        types = [kind, other] + [r.choice(kinds) for _ in range(size - 2)]
        rows = []
        for (u, v), op in zip(cells, types, strict=True):
            item = dict(x=u * pitch + dx, y=v * pitch + dy)
            if op in ("hole", "boss", "pocket"):
                item.update(diameter=r.choice([6, 8, 11, 13]))
                if op == "boss":
                    item["height"] = r.choice([3, 4, 7])
                if op == "pocket":
                    item["recess"] = r.choice([2, 5, 6])
            else:
                item.update(length=r.choice([16, 20, 23]), width=r.choice([6, 8, 11]))
            rows.append(item)
        sizes = sorted(rows[0].keys() - {"x", "y"})
        if mode in ("group", "size"):
            for field in sizes:
                rows[1][field] = rows[0][field]
        # Give an ambiguous alignment two plausible earlier anchors with
        # the same coordinate. Either is a valid nominal interpretation.
        axis = "y" if horizontal else "x"
        if mode == "ambiguous":
            extra = (gx - 1, gy) if horizontal else (gx, gy - 1)
            if extra in cells[3:]:
                j = cells.index(extra)
                rows[j], rows[2] = rows[2], rows[j]
                types[j], types[2] = types[2], types[j]
            else:
                rows[2].update(x=extra[0] * pitch + dx, y=extra[1] * pitch + dy)
        order = list(range(size))
        r.shuffle(order)
        if mode == "group":
            order.remove(1)
            order.insert(order.index(0) + 1, 1)
        if mode == "ambiguous":
            order.remove(1)
            order.append(1)

        def key(j, field):
            return f"f{order.index(j) + 1}_{field}"

        params = dict(width=8 * pitch, depth=8 * pitch, thickness=10)
        features = []
        for j in order:
            f = dict(kind=types[j], mirror="none", x_from="center", y_from="center")
            for field, val in rows[j].items():
                f[field] = key(j, field)
                params[f[field]] = val
            features.append(f)
        evidence = {}
        choices = []
        truth = {}
        # Within a row or column, designers often drive adjacent positions
        # from the low end. Reverse the direction on some complete layouts.
        direction = -1 if r.random() < 0.15 else 1
        hidden = {}
        if mode != "independent":
            for field, along in [("x", "y"), ("y", "x")]:
                for j, item in enumerate(rows):
                    for k, peer in enumerate(rows):
                        if (
                            item[field] == peer[field]
                            and direction * (item[along] - peer[along]) == pitch
                            and r.random() < 0.92
                        ):
                            hidden[key(j, field)] = key(k, field)
        if mode == "size":
            a, b = (0, 1) if direction > 0 else (1, 0)
            for field in sizes:
                if r.random() < 0.87:
                    hidden[key(b, field)] = key(a, field)
        # The ambiguous query has two equally eligible sources. Its source
        # cannot depend on the target of that query.
        if mode == "ambiguous":
            hidden = {k: v for k, v in hidden.items() if v != key(1, axis)}
            ambiguous_source = r.choice([key(0, axis), key(2, axis)])
            hidden[key(1, axis)] = ambiguous_source
        if mode == "group":
            for field in sizes:
                dest, src = key(1, field), key(0, field)
                evidence[dest] = dict(shared=src)
                if r.random() < 0.8:
                    hidden[dest] = src
        # Background coincidences can also be intentional. Pick an anchor
        # consistently within a field and avoid hidden cycles.
        for j in order:
            for field, val in rows[j].items():
                target = key(j, field)
                candidates = [key(k, field) for k in order if k != j and rows[k].get(field) == val]
                required = False
                if target in evidence:
                    opts = ["independent", evidence[target]["shared"]]
                    required = True
                elif mode == "ambiguous" and field == axis and j == 1:
                    opts = [key(0, field), key(2, field)]
                    r.shuffle(opts)

                    required = True
                else:
                    candidates = [
                        k
                        for k in candidates
                        if k not in evidence and not (mode == "ambiguous" and k == key(1, axis))
                    ]
                    if not candidates:
                        continue
                    opts = ["independent", *candidates]
                    if (
                        mode != "independent"
                        and target not in hidden
                        and j >= 2
                        and r.random() < 0.05
                    ):
                        src = r.choice(candidates)
                        if not m.cyclic(hidden, target, src):
                            hidden[target] = src
                choices.append(
                    dict(
                        key=target,
                        options=opts,
                        required=required,
                        question="Review the edit source.",
                    )
                )
                truth[target] = hidden.get(target, "independent")
        yield (
            dict(
                request=dict(parameters=params, features=features, edits=[]),
                trace=dict(choices=choices, evidence=evidence, answers={}),
            ),
            truth,
            mode,
        )


def tensors(data):
    examples = [(x, c["options"].index(y[c["key"]])) for a, y, _ in data for c, x in m.inputs(a)]
    n = max(len(x) for x, _ in examples)
    x = torch.zeros(len(examples), n, m.DIM)
    mask = torch.zeros(len(examples), n, dtype=torch.bool)
    y = torch.tensor([i for _, i in examples])
    for i, (rows, _) in enumerate(examples):
        x[i, : len(rows)] = torch.tensor(rows)
        mask[i, : len(rows)] = True
    return x, mask, y


def evaluate(net, data):
    groups = {
        name: dict(total=0, correct=0, first_option_correct=0)
        for name in ["literal", "group", "ambiguous"]
    }
    true = predicted = matched = complete = baseline = grouped_only = 0
    for a, y, _ in data:
        correct = default = grouped = True
        for c in m.rank(a, net=net):
            field = c["key"]
            target = y[field]
            value = c["suggested"]
            tag = (
                "group"
                if field in a["trace"]["evidence"]
                else "ambiguous"
                if c["required"]
                else "literal"
            )
            stats = groups[tag]
            stats["total"] += 1
            stats["correct"] += value == target
            stats["first_option_correct"] += c["options"][0] == target
            grouped &= c["options"][-1 if tag == "group" else 0] == target
            correct &= value == target
            default &= c["options"][0] == target
            true += target != "independent"
            predicted += value != "independent"
            matched += value == target != "independent"
        complete += correct
        baseline += default
        grouped_only += grouped
    return dict(
        layouts=len(data),
        all_choices_correct=complete,
        first_option_all_correct=baseline,
        grouped_only_all_correct=grouped_only,
        by_evidence=groups,
        true_links=true,
        suggested_links=predicted,
        matched_links=matched,
    )


def train(path=m.WEIGHTS, report=REPORT, n=3000, epochs=20):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    net = m.Ranker()
    x, mask, y = tensors(layouts(n))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(epochs):
        for idx in torch.randperm(len(y)).split(256):
            logits = net(x[idx]).masked_fill(~mask[idx], -1e9)
            loss = cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as f:
        torch.save(dict(schema=m.SCHEMA, state=net.state_dict()), f)
    result = dict(
        seed=SEED,
        training_layouts=n,
        training_choices=len(y),
        epochs=epochs,
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope="Synthetic graph choices only. Disjoint grid pitch ranges, shared label generator. Hidden edit intent can differ at identical dimensions.",
        held=evaluate(m.load(path), list(layouts(600, True))),
    )
    report = Path(report)
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=m.WEIGHTS)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()
    train(args.output, args.report)
