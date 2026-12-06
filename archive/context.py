"""Train an operation-level transformer over frozen local CAD representations."""

import argparse
import hashlib
import itertools
import json
import math
import time

import torch
from torch import nn

from . import axis_check, frame, general as g, unified as u
from .hybrid_native import require
from .dimension_links import with_links, START
from .context_data import RANK

OUT = frame.ROOT / "results/context"
WEIGHTS = frame.ROOT / "weights/context.pt"
REL = ("leftmost", "rightmost", "shortest", "tallest", "narrowest", "widest", "earliest", "latest")
SELECTORS = frame.ORD + REL
SPLITS = list(map(len, frame.HEADS.values()))
BOSS = ("x", "y", "height", "diameter")
PERMS = list(itertools.permutations(BOSS))
ROLE_IDX = torch.tensor([[frame.ROLES.index(k) for k in p] for p in PERMS])


class Design(nn.Module):
    """Each query marks one cut. Parent evidence must travel to candidates by attention."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 48))
        self.metadata = nn.Linear(9 + len(SELECTORS), 48)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                48, 4, 96, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(2)
        )
        self.norm = nn.LayerNorm(48)
        self.pointer = nn.Linear(48, 1)
        self.delta = nn.Linear(48, sum(SPLITS))
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x, valid, eligible, ablate=False):
        h = self.local(x[:, :, :48]) * 0.25 + self.metadata(x[:, :, 48:])
        mask = None
        if ablate:
            # Padded queries must retain an unmasked key to avoid all-masked rows.
            mask = (
                ~torch.eye(x.size(1), dtype=torch.bool, device=x.device)[None] & valid[:, :, None]
            ).repeat_interleave(4, dim=0)
        for layer in self.layers:
            h = layer(h, src_mask=mask, src_key_padding_mask=~valid)
        h = self.norm(h)
        return self.pointer(h).squeeze(-1).masked_fill(~eligible, -torch.inf), self.delta(h).tanh()


def selector(words):
    names = set(words) & set(REL)
    if names:
        require(len(names) == 1 and not set(words) & set(frame.ORD), "Name just one relative boss.")
        name = next(iter(names))
        require(
            any(a == name and b == "boss" for a, b in zip(words, words[1:])),
            "Specify the relative boss explicitly.",
        )
        return name
    names = set(words) & set(frame.ORD)
    return (
        next(iter(names))
        if len(names) == 1 and set(words) & {"feature", "boss", "parent"}
        else None
    )


def canonical(words):
    # The CNN has never seen relative selectors. Preserve measurements and token positions.
    return ["previous" if w in REL else w for w in words]


def metrics(words, mentions, scores):
    if len(mentions) != 4 or set(g.units(mentions)) != {"length"}:
        return None
    s = scores[[j for j, w in enumerate(words) if w in ("@", "#")]]
    perm = PERMS[int(s[torch.arange(4), ROLE_IDX].sum(1).argmax())]
    values = dict(zip(perm, [v for _, v in mentions], strict=True))
    return [values[k] for k in ("x", "height", "diameter")]


def represent(local, clauses):
    """No target graph enters feature extraction, masking, ordering, or normalization."""
    x = nn.utils.rnn.pad_sequence([u.encode(canonical(w), local.vocab) for w, _ in clauses], True)
    tokens, pooled = local.net.features(x)
    roles = local.net.role(tokens)
    logits = local.net.tags(pooled)
    choices = [
        i
        for i, (w, m) in enumerate(clauses)
        if len(m) == 3 and "rightangle" not in w and set(g.units(m)) == {"length"}
    ]
    require(choices, "Which three explicit dimensions define the plate?")
    stock = max(choices, key=lambda i: float(logits[i, 0] - logits[i, 1 : SPLITS[0]].max()))
    order = [stock] + [i for i in range(len(clauses)) if i != stock]
    selectors = {j: name for j, i in enumerate(order) if (name := selector(clauses[i][0]))}
    n = len(clauses)
    meta = torch.zeros(n, 9 + len(SELECTORS))
    numeric = {}
    for j, i in enumerate(order):
        if j:
            if j <= 4:
                meta[j, j - 1] = 1
            meta[j, 4] = j / 4
            values = metrics(*clauses[i], roles[i])
            if values is not None and j not in selectors:
                numeric[j] = values
    if numeric:
        values = torch.tensor(list(numeric.values()), dtype=torch.float32)
        meta[list(numeric), 5:8] = (values - values.mean(0)) / values.std(
            0, unbiased=False
        ).clamp_min(1e-5)
        meta[list(numeric), 8] = 1
    rows = []
    for j in selectors or [None]:
        features = meta.clone()
        eligible = torch.zeros(n, dtype=torch.bool)
        if j is not None:
            features[j, 9 + SELECTORS.index(selectors[j])] = 2
            eligible[1:j] = True
        rows.append((torch.cat((pooled[order], features), 1), eligible))
    return order, selectors, roles, logits, rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def dataset(local, split):
    from . import context_data, frame_data

    digest = hashlib.sha256()
    samples = []
    counts = {}
    for name, rows in (
        ("frame", (r for r in frame_data.data() if r["split"] == split)),
        ("context", context_data.data(split)),
    ):
        counts[name] = 0
        for row in rows:
            counts[name] += 1
            digest.update(json.dumps(row, sort_keys=True).encode())
            clauses = [(g.normalize_spatial(w), m) for w, m in g.parse(row["prompt"])]
            order, selectors, _, logits, variants = represent(local, clauses)
            fs = [dict(kind="plate"), *row["request"]["features"]]
            require(order == list(range(len(fs))), "Expected stock first in training.")
            tags = torch.tensor(
                [
                    [
                        v.index(f[k]) if k in f and k != "parent" else -100
                        for k, v in frame.HEADS.items()
                    ]
                    for f in fs
                ]
            )
            for j, (x, eligible) in zip(selectors or [None], variants, strict=True):
                parent = fs[j]["parent"] if j else -100
                if parent == -100:
                    eligible[0] = True
                samples.append(
                    (x, eligible, torch.ones_like(eligible), logits, tags, torch.tensor([parent]))
                )
    arrays = tuple(
        nn.utils.rnn.pad_sequence(column, True, padding_value=-100 if k == 4 else 0)
        for k, column in enumerate(zip(*samples, strict=True))
    )
    return arrays, dict(designs=counts, passes=len(samples), sha256=digest.hexdigest())


def epoch(model, arrays, opt=None):
    model.train(opt is not None)
    total = correct = count = 0
    ids = torch.randperm(len(arrays[0])) if opt else torch.arange(len(arrays[0]))
    with torch.set_grad_enabled(opt is not None):
        for batch in ids.split(128):
            x, eligible, valid, base, tags, target = [a[batch] for a in arrays]
            pointer, delta = model(x, valid, eligible)
            ce = nn.functional.cross_entropy
            losses = ce(pointer, target[:, 0], reduction="sum")
            for k, head in enumerate((base + delta).split(SPLITS, -1)):
                losses = losses + 0.2 * ce(head.transpose(1, 2), tags[:, :, k], reduction="sum")
            loss = losses / len(batch)
            if opt:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2)
                opt.step()
            total += float(losses.detach())
            correct += int(pointer.argmax(1).eq(target[:, 0]).sum())
            count += int(target.ne(-100).sum())
    return dict(loss=total / len(ids), correct=correct, pointers=count)


def train(seeds, epochs, threads, out=OUT, dest=WEIGHTS):
    start = time.monotonic()
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    local = frame.load(frame.CONTROL)
    sets, stats = {}, {}
    for split in ("train", "validation"):
        sets[split], stats[split] = dataset(local, split)
        print(split, stats[split], flush=True)
    report = dict(
        data=stats,
        threads=threads,
        torch=str(torch.__version__),
        cnn_sha256=sha(frame.CONTROL),
        frozen=sum(p.numel() for p in local.net.parameters()),
        runs=[],
    )
    best = math.inf
    for seed in seeds:
        torch.manual_seed(seed)
        model = Design()
        report["trainable"] = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        run = dict(seed=seed, history=[])
        low = math.inf
        path = dest.with_name(f"{dest.stem}-{seed}.pt")
        for i in range(1, epochs + 1):
            if i > epochs * 0.75:
                opt.param_groups[0]["lr"] = 0.0007
            record = dict(
                epoch=i,
                train=epoch(model, sets["train"], opt),
                validation=epoch(model, sets["validation"]),
            )
            print(seed, record, flush=True)
            run["history"].append(record)
            score = record["validation"]["loss"]
            if score < low:
                low = score
                run["selected"] = i
                torch.save(
                    dict(
                        version=1,
                        seed=seed,
                        epoch=i,
                        cnn_sha256=report["cnn_sha256"],
                        state=model.state_dict(),
                    ),
                    path,
                )
        run["checkpoint_sha256"] = sha(path)
        report["runs"].append(run)
        if low < best:
            best = low
            dest.write_bytes(path.read_bytes())
            report["selected_seed"] = seed
        report.update(seconds=time.monotonic() - start, checkpoint_sha256=sha(dest))
        (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def extreme(name, values):
    require(values, "Specify an earlier plain boss.")
    best = RANK[name][1](values.values())
    matches = [i for i, v in values.items() if v == best]
    require(len(matches) == 1, f"More than one boss is {name}. Name an explicit feature.")
    return matches[0]


def symbolic_parent(name, j, order, clauses, roles, logits):
    if name in frame.ORD:
        return frame.reference(clauses[order[j]][0], j)[0]
    field, _ = RANK[name]
    values = {}
    for k in range(1, j):
        i = order[k]
        if frame.HEADS["kind"][int(logits[i, : SPLITS[0]].argmax())] != "boss":
            continue
        dims = metrics(*clauses[i], roles[i])
        if dims is not None:
            values[k] = k if field == "order" else dims[("x", "height", "diameter").index(field)]
    return extreme(name, values)


def verify_relative(proposal):
    """Check the decoded nominal geometry. Never substitute the reference answer."""
    req = proposal["request"]
    fs = req["features"]
    indices = [i for i, t in enumerate(proposal["trace"]) if i != proposal["stock_clause"]]
    for j, i in enumerate(indices):
        ptr = proposal["trace"][i].get("pointer")
        if not ptr or ptr["selector"] not in REL:
            continue
        name = ptr["selector"]
        field, _ = RANK[name]
        values = {}
        for k, f in enumerate(fs[:j], 1):
            if f["kind"] != "boss":
                continue
            require(
                f["mirror"] == "none" and f["x_from"] == "center" and f["y_from"] == "center",
                "Use single center-referenced bosses for relative attachment, or specify a feature number.",
            )
            values[k] = k if field == "order" else req["parameters"][f[field]]
        expected = extreme(name, values)
        ptr["nominal_check"] = expected
        if expected != fs[j]["parent"]:
            proposal["warnings"].append(
                f"The {name} boss is feature {expected}, but the proposed cut follows feature {fs[j]['parent']}. Correct the attachment before export."
            )
            proposal["questions"].append(f"Should feature {j + 1} follow feature {expected}?")
    return proposal


class Parser(frame.Parser):
    def __init__(self, checkpoint, *, ablate=False, symbolic=False):
        require(
            checkpoint["version"] == 1 and checkpoint["cnn_sha256"] == sha(frame.CONTROL),
            "Incompatible local CAD checkpoint.",
        )
        super().__init__(torch.load(frame.CONTROL, map_location="cpu", weights_only=True))
        self.design = Design()
        self.design.load_state_dict(checkpoint["state"])
        self.design.eval()
        self.ablate = ablate
        self.symbolic = symbolic
        self.kind = "context"

    def scores(self, clauses):
        order, selectors, roles, logits, rows = represent(self, clauses)
        x, eligible = (torch.stack(v) for v in zip(*rows, strict=True))
        pointer, delta = self.design(x, torch.ones_like(eligible), eligible, self.ablate)
        pointers = {}
        for b, (j, name) in enumerate(selectors.items()):
            require(j > 1, "Name an earlier supporting boss.")
            pred = int(pointer[b].argmax())
            if self.symbolic:
                pred = symbolic_parent(name, j, order, clauses, roles, logits)
            pointers[order[j]] = dict(
                predicted=pred,
                selector=name,
                probability=float(pointer[b].softmax(0)[pred]),
                source="symbolic"
                if self.symbolic
                else "attention"
                if not self.ablate
                else "diagonal",
            )
        refined = logits.clone()
        refined[order] += delta.mean(0)
        return order, roles, refined.split(SPLITS, -1), pointers

    @torch.inference_mode()
    def pointers(self, prompt):
        suffix = START.search(prompt)
        clauses = g.parse(prompt[: suffix.start()] if suffix else prompt)
        order, _, _, ptr = self.scores([(g.normalize_spatial(w), m) for w, m in clauses])
        return {order.index(i): p["predicted"] for i, p in ptr.items()}

    def candidates(self, clauses, limit):
        order, roles, tags, pointers = self.scores(clauses)
        a, q = self.decode_scores(clauses, limit, roles, tags, pointers, order[0])
        return a | dict(stock_clause=order[0]), q

    @with_links
    def inspect(self, prompt, limit=32, normalize=True):
        proposal = axis_check.check(super().inspect(prompt, limit, normalize))
        return verify_relative(
            proposal | dict(mode="context", cross_attention=not self.ablate, symbolic=self.symbolic)
        )


def load(path=WEIGHTS, *, ablate=False, symbolic=False):
    return Parser(
        torch.load(path, map_location="cpu", weights_only=True), ablate=ablate, symbolic=symbolic
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[613, 614, 615])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    train(args.seeds, args.epochs, args.threads)
