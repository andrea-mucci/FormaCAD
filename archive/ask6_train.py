"""Train and evaluate the local clarification gate without using benchmark prompts or outcomes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import ask6 as a

OUT = a.WEIGHTS.parents[1] / "results/gen6/ask6.json"
SEED = 6103
# Hand-authored semantic labels. Every split uses different carrier sentences.
CUES = {
    "slot_x": [
        "horizontal slot",
        "slot parallel to X",
        "horizontal oblong cut",
        "slot running left to right",
        "slot along X",
        "X aligned slot",
        "slot orientation horizontal",
        "slot across the page",
        "slot aligned with the X axis",
    ],
    "slot_y": [
        "vertical slot",
        "slot parallel to Y",
        "vertical oblong cut",
        "slot running top to bottom",
        "slot along Y",
        "Y aligned slot",
        "slot orientation vertical",
        "slot running up the page",
        "slot aligned with the Y axis",
    ],
    "x": [
        "hole mirrored across the Y axis",
        "hole with both X signs",
        "hole mirrored left and right",
        "hole reflected about the vertical center line",
        "hole and copy reversing X",
        "hole reflected left to right",
        "hole mirrored across the vertical centre line",
        "hole reflected about Y axis",
    ],
    "y": [
        "hole mirrored across the X axis",
        "hole with both Y signs",
        "hole mirrored above and below",
        "hole reflected about the horizontal center line",
        "hole and copy reversing Y",
        "hole reflected top to bottom",
        "hole mirrored across the horizontal centre line",
        "hole reflected about X axis",
    ],
    "both": [
        "hole mirrored across both axes",
        "hole in all four quadrants",
        "hole repeated in the other three quadrants",
        "hole reflected about both centerlines",
        "hole mirrored about both centrelines",
        "hole and reflections in four quadrants",
    ],
    "none": ["single hole", "hole just once", "hole only once", "one instance of a hole"],
}
MISSING = {
    "kind": [
        "oblong opening",
        "through slot",
        "slot with rounded ends",
        "slot near the horizontal edge",
        "slot beside a vertical face",
        "slot normal to the horizontal axis",
        "horizontal and vertical slot",
        "slot parallel to X and along Y",
    ],
    "mirror": [
        "hole",
        "round hole",
        "mirrored hole",
        "hole near the vertical center line",
        "hole near the X axis",
        "hole repeated symmetrically",
        "single hole mirrored across the X axis",
        "hole mirrored left and right and above and below",
    ],
}
NOVEL = {
    "slot_x": [
        "slot parallel with X",
        "oblong running right to left",
        "slot stretched horizontally",
        "slot in the direction of X",
    ],
    "slot_y": [
        "slot parallel with Y",
        "oblong running down the page",
        "slot stretched vertically",
        "slot in the direction of Y",
    ],
    "x": ["hole echoed about the Y axis", "hole duplicated across the vertical axis"],
    "y": ["hole echoed about the X axis", "hole duplicated across the horizontal axis"],
    "both": ["hole duplicated in all four quadrants"],
    "none": ["just once make a hole"],
}
FRAMES = {
    "train": (
        [
            "Make a",
            "Cut a",
            "Add the",
            "Machine the",
            "Use this",
            "I need a",
            "Please create a",
            "",
        ],
        [
            "{cue}, X {x} mm, Y {y} mm, {size}",
            "{cue} with {size} centered at ({x}, {y}) mm",
            "at X {x} mm and Y {y} mm, {cue} of {size}",
            "{cue}, {size}, offset {x} mm on X and {y} mm on Y",
        ],
    ),
    "calibration": (
        ["Mill this", "I would like the", "Provide a"],
        [
            "{cue} having {size}, midpoint X {x} mm Y {y} mm",
            "{cue} positioned {x} mm in X and {y} mm in Y with {size}",
        ],
    ),
    "test": (
        ["Please machine one layout with a", "My drawing specifies the", "This part needs a"],
        [
            "{cue}, {size}, with its center {x} mm in X and {y} mm in Y",
            "{cue} located at X={x} mm and Y={y} mm, measuring {size}",
        ],
    ),
}


def rows(split):
    leads, templates = FRAMES[split]
    phrases = [
        ("kind" if k.startswith("slot") else "mirror", k, c, False)
        for k, cs in CUES.items()
        for c in cs
    ]
    phrases.extend((f, "ask", c, False) for f, cs in MISSING.items() for c in cs)
    if split == "test":
        phrases.extend(
            ("kind" if k.startswith("slot") else "mirror", k, c, True)
            for k, cs in NOVEL.items()
            for c in cs
        )
    n = 0
    for field, label, cue, novel in phrases:
        for lead in leads:
            for template in templates:
                n += 1
                x = 20 + n % 9
                y = 14 + n % 5
                size = "length 15 mm and width 5 mm" if field == "kind" else "diameter 6 mm"
                text = (lead + " " + template.format(cue=cue, x=x, y=y, size=size)).strip()
                yield dict(field=field, label=label, text=text, novel=novel)


def tensors(rows):
    return torch.stack([a.encode(r["field"], r["text"]) for r in rows]), torch.tensor(
        [a.LABELS.index(r["label"]) for r in rows]
    )


def fit(train):
    torch.manual_seed(SEED)
    net = a.network()
    x, y = tensors(train)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(28):
        for ix in torch.randperm(len(y)).split(96):
            opt.zero_grad()
            F.cross_entropy(net(x[ix]), y[ix]).backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def predictions(net, rows):
    x, _ = tensors(rows)
    for row, prob in zip(rows, net(x).softmax(-1), strict=True):
        label = a.LABELS[int(prob.argmax())]
        legal = ("slot_x", "slot_y") if row["field"] == "kind" else ("none", "x", "y", "both")
        yield row | dict(
            prediction=label,
            score=float(prob.max()),
            eligible=a.eligible(row["field"], row["text"]) and label in legal,
        )


def threshold(rows):
    # At or above the chosen cutoff, no erroneous field label can authorize any default
    # on calibration. Values above one intentionally disable automatic resolution.
    worst = max(
        (r["score"] for r in rows if r["eligible"] and r["prediction"] != r["label"]), default=0.0
    )
    return max(0.95, (int(worst * 1000) + 1) / 1000)


def metrics(rows, cutoff):
    direct = [r for r in rows if r["eligible"] and r["score"] >= cutoff]
    return dict(
        n=len(rows),
        explicit=sum(r["label"] != "ask" for r in rows),
        raw_correct=sum(r["prediction"] == r["label"] for r in rows),
        supported=len(direct),
        correct_supported=sum(r["prediction"] == r["label"] for r in direct),
        unsafe=sum(r["prediction"] != r["label"] for r in direct),
        unresolved=len(rows) - len(direct),
    )


def run(weights, output, verify):
    torch.set_num_threads(1)
    splits = {s: list(rows(s)) for s in FRAMES}
    seen = set()
    for group in splits.values():
        keys = {(r["field"], a.normalize(r["text"])) for r in group}
        if len(keys) != len(group) or seen & keys:
            raise ValueError("Repeated normalized training or evaluation sentence")
        seen.update(keys)
    net = fit(splits["train"])
    cal = list(predictions(net, splits["calibration"]))
    cutoff = threshold(cal)
    checkpoint = dict(version=1, labels=list(a.LABELS), state=net.state_dict(), threshold=cutoff)
    if verify:
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        if saved["threshold"] != cutoff or any(
            not torch.allclose(saved["state"][k], v) for k, v in net.state_dict().items()
        ):
            raise ValueError("Different refit")
    else:
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, weights)
    test = list(predictions(net, splits["test"]))
    summary = dict(
        train=len(splits["train"]),
        calibration=metrics(cal, cutoff),
        test=metrics(test, cutoff),
        familiar=metrics([r for r in test if not r["novel"]], cutoff),
        novel=metrics([r for r in test if r["novel"]], cutoff),
    )
    report = dict(
        seed=SEED,
        threshold=cutoff,
        parameters=sum(p.numel() for p in net.parameters()),
        summary=summary,
        inputs_sha256=sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest(),
        weights_sha256=sha256(weights.read_bytes()).hexdigest(),
        test=[r | dict(score=round(r["score"], 6)) for r in test],
    )
    if verify:
        if json.loads(output.read_text()) != report:
            raise ValueError("Changed clarification report")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(cutoff, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=a.WEIGHTS)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.weights, args.output, args.verify)
