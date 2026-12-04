"""Extend Gen-1 relationship translation with varied ways to describe shared dimensions."""

import hashlib
import json
import random
import time
import torch
from . import gen_data as d, gen_model as m

OUT = d.ROOT / "results/gen2"
WEIGHTS = d.ROOT / "weights/links2.pt"


def shared(r, held):
    def pick(words):
        return r.choice(words.split("|"))

    i = r.randint(2, 16)
    j = r.randint(1, i - 1)
    t = d.identifier(r, i)
    s = d.identifier(r, j)
    origin = pick("parent|parent|plate|ref|ref|ref|ref")
    if origin == "parent":
        s = pick(
            "parent|its parent boss|supporting boss|parent feature|its parent|the boss supporting it"
        )
    if origin == "plate":
        s = pick("plate|base plate|stock")
    field = pick("diameter|diameter|recess|recess|height|x|y|width|length|bore")
    source = field
    if origin == "plate":
        source = pick("thickness|depth|width")
    elif origin == "parent":
        source = r.choice(
            ["height", "diameter", "height"]
            if field == "recess"
            else ["height", "diameter", "x", "y"]
        )
    elif r.random() < 0.2:
        source = pick("height|diameter|length|width|recess")
    labels = dict(d.FIELDS)
    labels.update(
        diameter="diameter|diameter|hole diameter|opening diameter|diameter dimension",
        recess="depth|pocket depth|recess|recess depth|cut depth|depth of the pocket",
    )
    a = pick(labels[field])
    b = pick((d.PLATE if origin == "plate" else labels)[source])
    target = d.name(r, t, a)
    driver = d.name(r, s, b)
    if held == "test":
        pattern = pick(
            "S determines the value to use for T|T should mirror changes made to S|assign T the dimension specified by S"
        )
    elif held:
        pattern = pick(
            "let T change whenever S changes|use the value of S to control T|T should always stay identical to S"
        )
    else:
        pattern = pick(
            "keep T linked to S|have T copy S|T takes its value from S|size T using S|reuse S to set T|whenever S changes update T to match|S drives T|tie T directly to S|T follows S|T tracks S|use S as T|copy S into T|T must remain equal to S|T should share a parameter with S|give T the value of S|set T to the same value as S|make T identical to S|keep T synchronized with S|use the value from S for T|T should vary with S|T should match S even after resizing|drive T using S|change T when S changes|if S changes update T automatically|match T with S|use S to size T|connect T to S"
        )
        if r.random() < 0.35:
            target = t
            pattern = pick(
                f"for T set its {a} from S|let T inherit its {a} from S|on T use S for the {a}|give T a {a} matching S|T should take its {a} from S|for T keep the {a} equal to S|when S changes T should copy it for its {a}"
            )
        if field == source and origin == "ref" and r.random() < 0.35:
            target, driver = t, s
            pattern = pick(
                f"let T and S share the same {a}|use the same {a} on T as on S|T inherits the {a} from S|copy the {a} of S to T|give T the {a} used on S|for T reuse the {a} from S|when the {a} of S changes T should follow it|make T match S in {a}|use one {a} for S and T"
            )
    rev = origin == "ref" and pattern.index("S") < pattern.index("T")
    return dict(
        kind="link",
        text=pattern.replace("T", target).replace("S", driver),
        tokens=[
            "bind",
            "ref1" if rev else "ref0",
            field,
            ("ref0" if rev else "ref1") if origin == "ref" else origin,
            source,
            "one",
            "zero",
        ],
    )


def datasets():
    old = {k: list(d.data(k)) for k in ("train", "validation", "test")}
    deny = set((d.OUT / "exclude.txt").read_text().splitlines()) | set(
        (OUT / "language-exclude.txt").read_text().splitlines()
    )
    deny.update(d.fingerprint(x["text"]) for group in old.values() for x in group)
    rng = random.Random(819)
    result = {}
    for split, n, replay in [("train", 4800, 4800), ("validation", 300, 300), ("test", 300, 0)]:
        rows = []
        while len(rows) < n:
            row = shared(rng, split if split != "train" else False)
            key = d.fingerprint(row["text"])
            if key not in deny:
                rows.append(row)
                deny.add(key)
        result[split] = rows + rng.sample(old[split], replay)
    return result


def train(
    *, dataset=datasets, seed=819, initial=m.WEIGHTS, weights=WEIGHTS, output=OUT / "links.json"
):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    start = time.monotonic()
    sets = dataset()
    base = m.load(initial)
    vocab = base.vocab.copy()
    for r in sets["train"]:
        for w in m.tokenize(r["text"], r["kind"])[0]:
            vocab.setdefault(w, len(vocab) + 2)
    net = m.Model(len(vocab) + 2, len(base.outputs))
    state = base.model.state_dict()
    emb = net.word.weight.detach().clone()
    emb[: len(state["word.weight"])] = state["word.weight"]
    emb[len(state["word.weight"]) :] = state["word.weight"][1]
    net.load_state_dict(state | {"word.weight": emb})
    data = {k: m.tensors(v, vocab, base.outputs) for k, v in sets.items() if k != "test"}
    opt = torch.optim.AdamW(net.parameters(), lr=0.0002)
    report = dict(
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        base=m.digest(initial),
        data={
            k: dict(
                n=len(v), sha256=hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            )
            for k, v in sets.items()
        },
        history=[],
    )
    best = float("inf")
    for i in range(4):
        if i == 3:
            opt.param_groups[0]["lr"] = 0.00006
        row = dict(
            epoch=i + 1,
            train=m.epoch(net, data["train"], opt),
            validation=m.epoch(net, data["validation"]),
        )
        report["history"].append(row)
        print(row, flush=True)
        if row["validation"]["loss"] < best:
            best = row["validation"]["loss"]
            report["selected"] = i + 1
            torch.save(
                dict(version=1, vocab=vocab, outputs=base.outputs, state=net.state_dict()), weights
            )
    report.update(seconds=time.monotonic() - start, sha256=m.digest(weights))
    parser = m.load(weights)
    correct = rejected = 0
    for r in sets["test"]:
        try:
            correct += parser.translate(r["text"], "link")["tokens"] == r["tokens"]
        except ValueError:
            rejected += 1
    report["test"] = dict(correct=correct, rejected=rejected, n=len(sets["test"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    train()
