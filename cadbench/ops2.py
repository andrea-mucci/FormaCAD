"""Generate complete, typed plate programs one operation and argument at a time."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import time

import torch
from torch import nn
from . import frame as f, context as c, general as g, unified as u
from .hybrid_native import require

OUT = f.ROOT / "results/gen2"
WEIGHTS = f.ROOT / "weights/ops2.pt"
FIELDS = list(f.HEADS)[:4]
TOKENS = (
    ["pad", "start", "na", "next", "end"]
    + [k + "=" + v for k in FIELDS for v in f.HEADS[k]]
    + ["parent=" + v for v in c.SELECTORS]
    + ["arg=" + v for v in [*f.ROLES, "bore"]]
)
ID = {w: i for i, w in enumerate(TOKENS)}
L = 12
WIDTH = 320
IN = 48 + sum(len(f.HEADS[k]) for k in FIELDS) + 6 * len(f.ROLES) + len(c.SELECTORS) + 6 * 3
SEED = 813


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(split):
    from . import unified_data, general_data, frame_data, context_data

    for name, rows in (
        ("mixed", unified_data.data()),
        ("general", general_data.data()),
        ("frame", frame_data.data()),
        ("context", context_data.data(split)),
    ):
        for r in itertools.islice(
            (r for r in rows if r["split"] == split), 1500 if split == "train" else None
        ):
            yield name, r


def label(row, clauses):
    fs = [dict(kind="plate"), *row["request"]["features"]]
    offset = 0
    result = []
    for i, (op, (words, m)) in enumerate(zip(fs, clauses, strict=True)):
        roles = row["roles"][offset : offset + len(m)]
        offset += len(m)
        parent = c.selector(words) if op["kind"] in f.CHILD else None
        require(op["kind"] not in f.CHILD or parent, "Missing attachment")
        seq = (
            [k + "=" + op[k] if k in op else "na" for k in FIELDS]
            + ["parent=" + parent if parent else "na"]
            + ["arg=" + v for v in roles]
            + ["end" if i + 1 == len(fs) else "next"]
        )
        result.append([ID[w] for w in seq] + [0] * (L - len(seq)))
    require(offset == len(row["roles"]), "Missing measurement")
    return torch.tensor(result)


@torch.no_grad()
def encode(local, clauses):
    inputs = nn.utils.rnn.pad_sequence(
        [u.encode(c.canonical(w), local.vocab) for w, _ in clauses], True
    )
    tokens, pooled = local.net.features(inputs)
    logits = local.net.tags(pooled).split(c.SPLITS, -1)[:4]
    roles = local.net.role(tokens)
    features = torch.zeros(len(clauses), IN)
    features[:, :48] = nn.functional.layer_norm(pooled, (48,)) * 0.25
    features[:, 48:74] = torch.cat([t.softmax(-1) for t in logits], 1)
    rows = []
    for i, (words, m) in enumerate(clauses):
        sel = c.selector(words)
        if sel:
            features[i, 152 + c.SELECTORS.index(sel)] = 1
        for j, unit in enumerate(g.units(m)):
            features[i, 165 + 3 * j + ("length", "angle", "link").index(unit)] = 1
        rows.extend([(i, j) for j, w in enumerate(words) if w in ("@", "#")])
    n = [len(m) for _, m in clauses]
    a, b = zip(*rows, strict=True)
    flat = roles[list(a), list(b)]
    padded = nn.utils.rnn.pad_sequence(flat.split(n), True)
    features[:, 74 : 74 + padded.size(1) * 13] = (
        padded.softmax(-1)
        .masked_fill(
            torch.arange(padded.size(1))[None, :, None] >= torch.tensor(n)[:, None, None], 0
        )
        .flatten(1)
    )
    return features, logits, padded


def dataset(local, split):
    counts = Counter()
    h = hashlib.sha256()
    batch = []
    xs = []
    ys = []

    def flush():
        flat = list(itertools.chain.from_iterable(batch))
        all_x = encode(local, flat)[0]
        xs.extend(all_x.split(list(map(len, batch))))
        batch.clear()

    for name, row in sources(split):
        h.update(json.dumps([name, row], sort_keys=True).encode())
        counts[name] += 1
        clauses = [(g.normalize_spatial(w), m) for w, m in g.parse(row["prompt"])]
        ys.append(label(row, clauses))
        batch.append(clauses)
        if len(batch) >= 48:
            flush()
    if batch:
        flush()
    pad = nn.utils.rnn.pad_sequence
    return (pad(xs, True), pad(ys, True)), dict(
        designs=counts,
        operations=sum(map(len, ys)),
        tokens=sum(int(y.ne(0).sum()) for y in ys),
        sha256=h.hexdigest(),
    )


class Program(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(TOKENS), 24, padding_idx=0)
        self.input = nn.Linear(IN, WIDTH)
        self.history = nn.Linear(L * 24, WIDTH, bias=False)
        self.pos = nn.Parameter(torch.randn(17, WIDTH) * 0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                WIDTH, 4, 1280, 0.04, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(4)
        )
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 96))
        self.step = nn.Embedding(L, 16)
        self.rnn = nn.GRU(24 + 16 + 96 + 13, 96, batch_first=True)
        self.head = nn.Linear(96, len(TOKENS))

    def context(self, x, records):
        # Shift whole records, so operation i can see only already generated history.
        prev = nn.functional.pad(self.emb(records[:, :-1]).flatten(2), (0, 0, 1, 0))
        h = self.input(x) + 0.15 * self.history(prev) + self.pos[: x.size(1)]
        mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).triu(1)
        for block in self.blocks:
            h = block(h, src_mask=mask)
        return self.output(h)

    def decode(self, ctx, x, prev, offset=0, state=None):
        steps = torch.arange(offset, offset + prev.size(1), device=x.device)
        hints = nn.functional.pad(x[:, 74:152].view(-1, 6, 13), (0, 0, 5, 1))[:, steps]
        inp = torch.cat(
            [
                self.emb(prev),
                self.step(steps).expand(len(x), -1, -1),
                ctx[:, None, :].expand(-1, len(steps), -1),
                hints * 4,
            ],
            -1,
        )
        out, state = self.rnn(inp, state)
        return self.head(out), state

    def forward(self, x, y):
        ctx = self.context(x, y)
        valid = y[:, :, 0] != 0
        prev = nn.functional.pad(y[valid][:, :-1], (1, 0), value=ID["start"])
        return self.decode(ctx[valid], x[valid], prev)[0]


def epoch(net, data, opt=None):
    net.train(opt is not None)
    x, y = data
    lengths = y[:, :, 0].ne(0).sum(1)
    batches = (lengths + torch.rand(len(y))).argsort().split(96)
    loss = n = ok = 0
    with torch.set_grad_enabled(opt is not None):
        for i in torch.randperm(len(batches)):
            batch = batches[i]
            size = int(lengths[batch].max())
            a, b = x[batch, :size], y[batch, :size]
            logits = net(a, b)
            target = b[b[:, :, 0] != 0]
            ce = nn.functional.cross_entropy(
                logits.transpose(1, 2), target, ignore_index=0, reduction="sum"
            )
            count = int(target.ne(0).sum())
            if opt:
                opt.zero_grad(set_to_none=True)
                (ce / count).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            n += count
            loss += float(ce.detach())
            ok += int(((logits.argmax(-1) == target) | target.eq(0)).all(1).sum())
    return dict(loss=loss / n, teacher_exact=ok, operations=int(lengths.sum()))


def train(epochs=6, threads=5):
    start = time.monotonic()
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    local = f.load(f.CONTROL)
    sets = {}
    stats = {}
    for split in ("train", "validation"):
        sets[split], stats[split] = dataset(local, split)
        print(split, stats[split], flush=True)
    model = Program()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    report = dict(
        seed=SEED,
        threads=threads,
        torch=str(torch.__version__),
        encoder_sha256=digest(f.CONTROL),
        frozen=sum(p.numel() for p in local.net.parameters()),
        trainable=sum(p.numel() for p in model.parameters()),
        data=stats,
        history=[],
    )
    OUT.mkdir(exist_ok=True, parents=True)
    best = math.inf
    for i in range(1, epochs + 1):
        if i > epochs * 0.7:
            opt.param_groups[0]["lr"] = 0.0003
        row = dict(
            epoch=i,
            train=epoch(model, sets["train"], opt),
            validation=epoch(model, sets["validation"]),
        )
        report["history"].append(row)
        if row["validation"]["loss"] < best:
            best = row["validation"]["loss"]
            report["selected"] = i
            torch.save(
                dict(
                    version=1,
                    tokens=TOKENS,
                    encoder_sha256=digest(f.CONTROL),
                    state=model.state_dict(),
                ),
                WEIGHTS,
            )
        report.update(seconds=time.monotonic() - start, checkpoint_sha256=digest(WEIGHTS))
        (OUT / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(row, report["seconds"], flush=True)


def parent_index(selector, features, p):
    if selector in f.ORD:
        return len(features) if selector == "previous" else f.ORD.index(selector) + 1
    field, _ = c.RANK[selector]
    values = {}
    for j, op in enumerate(features, 1):
        if op["kind"] != "boss":
            continue
        require(
            op["mirror"] == "none" and op["x_from"] == op["y_from"] == "center",
            "Use single, centre-referenced bosses for comparisons.",
        )
        values[j] = j if field == "order" else p[op[field]]
    return c.extreme(selector, values)


def execute(program, inputs):
    """Replay typed records with copied measurements, without a model or prompt parser."""
    require(
        2 <= len(program) <= 17 and len(program) == len(inputs),
        "Expected a plate and one to sixteen operations.",
    )
    clauses = []
    choices = []
    for i, (record, m) in enumerate(zip(program, inputs, strict=True)):
        require(
            len(record) == 6 + len(m)
            and record[-1] == ("end" if i == len(program) - 1 else "next"),
            "Wrong record length or terminator.",
        )
        require(all(w in ID for w in record), "Unknown program token.")
        tags = {}
        for k, w in zip([*FIELDS, "parent"], record[:5], strict=True):
            if w != "na":
                require(w.startswith(k + "="), "Wrong argument position.")
                tags[k] = w.split("=")[1]
        kind = tags.get("kind")
        require(kind and (kind == "plate") == (i == 0), "Start with a single plate.")
        required = set(FIELDS) if i else {"kind"}
        if kind in f.CHILD:
            required.add("parent")
        require(tags.keys() == required, "Missing or extra operation fields.")
        if kind in f.CHILD:
            base = u.assemble(clauses, choices)["request"]
            tags["parent"] = parent_index(tags["parent"], base["features"], base["parameters"])
        require(all(w.startswith("arg=") for w in record[5:-1]), "Expected measurement copies.")
        roles = tuple(w.split("=")[1] for w in record[5:-1])
        require(
            all(
                unit == "link" or (unit == "angle") == (k in ("angle", "tilt"))
                for unit, k in zip(g.units(m), roles, strict=True)
            ),
            "Incompatible measurement units.",
        )
        if kind == "compound":
            require(
                "angle" in roles and "tilt" in roles and roles.index("angle") < roles.index("tilt"),
                "Use X then Y rotation.",
            )
        words = ["rightangle"] if kind == "countersink" and "recess" not in roles else []
        clauses.append((words, m))
        choices.append((tags, roles))
    a = u.assemble(clauses, choices)
    u.compile_graph(a["request"])
    return a


def legal_signatures(words, m, stock, selector):
    units = g.units(m)
    options = {}
    for kind in f.HEADS["kind"]:
        fields = u.fields(kind, "rightangle" in words)
        if (
            (kind == "plate") != stock
            or (kind in f.CHILD) != bool(selector)
            or len(fields) != len(m)
        ):
            continue
        if "rightangle" in words and kind != "countersink":
            continue
        if sum(k in ("angle", "tilt") for k in fields) < units.count("angle"):
            continue
        if sum(k not in ("angle", "tilt") for k in fields) < units.count("length"):
            continue
        options[kind] = fields
    require(options, "No operation matches the written dimensions, angles and parent.")
    return options


def legal(prefix, options, selector, mirror, units, last):
    j = len(prefix)
    if j == 0:
        return ["kind=" + k for k in options]
    kind = prefix[0].split("=")[1]
    if j < 4:
        if kind == "plate":
            return ["na"]
        k = FIELDS[j]
        if kind in f.CHILD:
            return [k + "=" + ("none" if k == "mirror" else "center")]
        if k == "mirror" and mirror:
            return ["mirror=" + mirror]
        return [k + "=" + v for v in f.HEADS[k]]
    if j == 4:
        return ["parent=" + selector if selector else "na"]
    if j == 5 + len(units):
        return ["end" if last else "next"]
    remaining = [k for k in options[kind] if "arg=" + k not in prefix]
    unit = units[j - 5]
    return [
        "arg=" + k
        for k in remaining
        if (unit == "link" or (unit == "angle") == (k in ("angle", "tilt")))
        and not (k == "tilt" and "angle" in remaining)
    ]


def source_prior(prefix, w, tags, roles):
    j = len(prefix)
    if j < 4 and w != "na":
        return tags[j][f.HEADS[FIELDS[j]].index(w.split("=")[1])]
    if w.startswith("arg="):
        kind = prefix[0].split("=")[1]
        role = w.split("=")[1]
        role = g.ROLE_MAPS.get(kind, {}).get(role, role)
        return roles[j - 5][f.ROLES.index(role)]
    return 0.0


def generate(model, x, tags, roles, clauses, limit, prior_weight, decoder_weight):
    """Beam search over complete programs. Every prefix is fed back into the decoder."""
    paths = [(0.0, [])]
    for i, (words, m) in enumerate(clauses):
        sel = c.selector(words)
        if (
            sel == "previous"
            and "#" in words
            and not any(
                left == "previous" and right in ("boss", "parent", "feature")
                for left, right in zip(words, words[1:])
            )
        ):
            # “reuse previous diameter” is a measurement alias, not an attachment.
            sel = None
        if set(words) & {"fifth", "sixth", "seventh", "eighth"} and set(words) & {
            "feature",
            "parent",
            "boss",
        }:
            raise ValueError("Use a supported earlier parent reference.")
        mirror = f.reflection(words) if i else None
        require(not sel or mirror in (None, "none"), "Child cuts inherit the parent's reflections.")
        options = legal_signatures(words, m, i == 0, sel)
        records = torch.zeros(len(paths), i + 1, L, dtype=torch.long)
        for b, (_, history) in enumerate(paths):
            for j, row in enumerate(history):
                records[b, j, : len(row)] = torch.tensor([ID[w] for w in row])
        ctx = model.context(x[: i + 1].expand(len(paths), -1, -1), records)[:, -1]
        units = g.units(m)
        beam = [(score, b, []) for b, (score, _) in enumerate(paths)]
        state = None
        for step in range(6 + len(m)):
            prev = torch.tensor([[ID[p[-1] if p else "start"]] for _, _, p in beam])
            scores, state = model.decode(
                ctx[[b for _, b, _ in beam]], x[i].expand(len(beam), -1), prev, step, state
            )
            scores = scores[:, 0].log_softmax(-1).tolist()
            candidates = []
            for q, (total, b, prefix) in enumerate(beam):
                for w in legal(prefix, options, sel, mirror, units, i + 1 == len(clauses)):
                    cost = decoder_weight * scores[q][ID[w]] + prior_weight * source_prior(
                        prefix, w, tags[i], roles[i]
                    )
                    candidates.append((total + cost, b, prefix + [w], q))
            require(candidates, "No legal program prefix.")
            candidates.sort(key=lambda item: -item[0])
            beam = [(total, b, prefix) for total, b, prefix, _ in candidates[:limit]]
            state = state[:, [q for *_, q in candidates[:limit]]].contiguous()
        paths = [(score, paths[b][1] + [prefix]) for score, b, prefix in beam]
    return paths


class Parser:
    def __init__(self, checkpoint, prior_weight=1.0, decoder_weight=1.0):
        require(
            checkpoint["version"] == 1
            and checkpoint["tokens"] == TOKENS
            and checkpoint["encoder_sha256"] == digest(f.CONTROL),
            "Incompatible operation checkpoint.",
        )
        self.encoder = f.load(f.CONTROL)
        self.model = Program()
        self.model.load_state_dict(checkpoint["state"])
        self.model.eval()
        self.prior_weight = prior_weight
        self.decoder_weight = decoder_weight

    def candidates(self, prompt, clauses, limit):
        from .axis_check import axes

        normalized = [(g.normalize_spatial(w), m) for w, m in clauses]
        x, heads, roles = encode(self.encoder, normalized)
        eligible = [
            i
            for i, (words, m) in enumerate(normalized)
            if len(m) == 3 and set(g.units(m)) == {"length"} and "rightangle" not in words
        ]
        require(eligible, "Specify three stock dimensions.")
        stock = max(eligible, key=lambda i: float(heads[0][i, 0] - heads[0][i, 1:].max()))
        order = [stock] + [i for i in range(len(clauses)) if i != stock]
        ordered = [normalized[i] for i in order]
        inputs = [m for _, m in ordered]
        tags = list(zip(*(head[order].log_softmax(-1).tolist() for head in heads), strict=True))
        paths = generate(
            self.model,
            x[order],
            tags,
            roles[order].log_softmax(-1).tolist(),
            ordered,
            limit,
            self.prior_weight,
            self.decoder_weight,
        )
        positions = [
            (order.index(i), 5 + j) for i, (_, m) in enumerate(clauses) for j in range(len(m))
        ]
        offsets = [sum(map(len, inputs[:i])) for i in range(len(order))]
        pairs = list(axes(prompt))
        rejected = []
        for rank, (score, raw) in enumerate(paths, 1):
            program = [r.copy() for r in raw]
            repairs = []
            for ix, iy in pairs:
                i, j = positions[ix]
                k, column = positions[iy]
                if i == k and (program[i][j], program[k][column]) == ("arg=y", "arg=x"):
                    program[i][j], program[k][column] = "arg=x", "arg=y"
                    repairs.append(f"Applied the explicit X and Y labels to operation {i}.")
            try:
                a = execute(program, inputs)
            except ValueError as exc:
                if "More than one boss" in str(exc):
                    raise
                rejected.append(str(exc))
                continue
            bindings = [a["bindings"][offsets[i] + j - 5] for i, j in positions]
            questions = []
            if rank > 1:
                repairs.append("Earlier generated programs failed geometry or binding checks.")
            if repairs:
                questions.append(
                    "Do the adjusted operation and dimension assignments match the intended part?"
                )
            if rank < len(paths) and paths[rank][0] >= score - 2:
                questions.append(
                    "An alternative program scored similarly. Check the operation types and copied dimensions."
                )
            for i, (words, m) in enumerate(ordered):
                if f.check_rotation(words, m):
                    questions.append(f"Confirm the X then Y rotation for feature {i}.")
                if i:
                    op = a["request"]["features"][i - 1]
                    if "parent" in op:
                        questions.append(
                            f"Should feature {i} remain attached to feature {op['parent']} after edits?"
                        )
                    elif op["mirror"] != "none":
                        questions.append(f"Confirm the reflection direction for feature {i}.")
            return dict(
                mode="ops2",
                prompt=prompt,
                review_required=True,
                request=a["request"],
                bindings=bindings,
                program=program,
                raw_program=raw,
                program_inputs=inputs,
                program_order=order,
                questions=questions,
                warnings=[
                    "Review all generated operations and dimensions before export. The program score is uncalibrated."
                ],
                repairs=repairs,
                rejected=rejected,
                rank=rank,
                score=math.exp(score / sum(map(len, program))),
                prior_weight=self.prior_weight,
                decoder_weight=self.decoder_weight,
            )
        raise ValueError("No valid generated program. " + rejected[0])

    @torch.inference_mode()
    def inspect(self, prompt, limit=16):
        require(type(limit) is int and 1 <= limit <= 64, "Use a beam width from 1 to 64.")
        proposals = []
        errors = []
        for clauses in g.partitions(prompt):
            try:
                proposals.append(self.candidates(prompt, clauses, limit))
            except ValueError as exc:
                errors.append(str(exc))
        require(proposals, errors[0] if errors else "No complete program.")
        return max(proposals, key=lambda a: a["score"])


def load(path=WEIGHTS, *, prior_weight=1.0, decoder_weight=1.0):
    require(
        math.isfinite(decoder_weight) and decoder_weight >= 0 and prior_weight + decoder_weight > 0,
        "Invalid decoder weight.",
    )
    require(math.isfinite(prior_weight) and prior_weight >= 0, "Invalid prior weight.")
    return Parser(
        torch.load(path, map_location="cpu", weights_only=True), prior_weight, decoder_weight
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--threads", type=int, default=5)
    train(**vars(p.parse_args()))
