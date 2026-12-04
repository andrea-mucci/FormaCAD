"""Local, from-scratch CAD language experiment. No source program is executed."""

import argparse
import ast
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tempfile
import time

import torch
from torch.nn import functional as F

from .fixtures import write_json, write_rows
from .train import Decoder, Shape, rotate

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "results/phase1-pilot/local-review.json"
BOS, SEP, EOS, PAD = 256, 257, 258, 259
CONTEXT = 768
WORD = re.compile(rb"[a-zA-Z_]+|.", re.S)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def admitted(data, review):
    """Admission applies only to this local experiment on the exact reviewed bytes."""
    if review.get("scope") != "local synthetic pilot only" or sha(data) != review.get(
        "pairs_sha256"
    ):
        raise ValueError("unreviewed dataset or scope")
    parts = {s: [] for s in ("train", "validation", "test")}
    ids = set()
    targets = set()
    families = {}
    prompts = set()
    for line in data.splitlines():
        r = json.loads(line)
        f, s = r["family"], r["split"]
        if (
            r["source"] != "project-authored procedural template"
            or r["group"] != "synthetic/" + f
            or s != review["families"].get(f)
            or s not in parts
            or r["task"] not in ("edit", "design")
            or r["id"] in ids
            or r["completion"] in targets
            or r["prompt"] in prompts
        ):
            raise ValueError("unexpected provenance, split or duplicate")
        families[f] = s
        ids.add(r["id"])
        targets.add(r["completion"])
        prompts.add(r["prompt"])
        parts[s].append(r)
    if families != review["families"] or not all(parts.values()):
        raise ValueError("missing reviewed family or split")
    return parts


class Codec:
    # Byte fallback and individual digits keep numbers lossless. Learn words on train only.
    def __init__(self, words):
        self.words = words
        self.ids = {w.encode(): 260 + i for i, w in enumerate(words)}

    @classmethod
    def fit(cls, rows):
        words = Counter(
            w
            for r in rows
            for k in ("prompt", "completion")
            for w in WORD.findall(r[k].encode())
            if len(w) > 1
        )
        return cls(sorted(w.decode() for w, n in words.items() if n >= 2))

    def encode(self, text):
        result = []
        for w in WORD.findall(text.encode()):
            result.extend([self.ids[w]] if w in self.ids else w)
        return result

    def decode(self, ids):
        return b"".join(
            bytes([i]) if i < 256 else self.words[i - 260].encode() for i in ids
        ).decode(errors="replace")

    def prefix(self, prompt):
        return [BOS, *self.encode(prompt), SEP]

    def example(self, r):
        prefix = self.prefix(r["prompt"])
        answer = self.encode(r["completion"]) + [EOS]
        if len(prefix) + len(answer) - 1 > CONTEXT:
            raise ValueError("example too long")
        return (prefix + answer)[:-1], [-100] * (len(prefix) - 1) + answer


def batches(examples, n, rng=None):
    # Bucket by length to minimize right padding. The causal mask hides future pads.
    order = sorted(examples, key=lambda x: len(x[0]))
    blocks = [order[i : i + n] for i in range(0, len(order), n)]
    if rng:
        rng.shuffle(blocks)
    for b in blocks:
        length = max(len(x) for x, _ in b)
        yield (
            torch.tensor([x + [PAD] * (length - len(x)) for x, _ in b]),
            torch.tensor([y + [-100] * (length - len(y)) for _, y in b]),
        )


def epoch(model, examples, opt=None, rng=None):
    model.train(opt is not None)
    total = correct = tokens = 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in batches(examples, 8, rng):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
            n = int((y != -100).sum())
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                (loss / n).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            total += loss.item()
            correct += int((logits.argmax(-1) == y).sum())
            tokens += n
    return dict(loss=total / tokens, accuracy=correct / tokens, tokens=tokens)


@torch.inference_mode()
def advance(model, ids, cache):
    # Prefill the complete prompt once, then append one token at a time.
    offset = cache[0][0].size(2) if cache else 0
    if offset and len(ids) != 1:
        raise ValueError("expected one incremental token")
    x = model.embed(torch.tensor([ids]))
    c, s = (a[offset : offset + len(ids)] for a in (model.cos, model.sin))
    updated = []
    for i, layer in enumerate(model.layers):
        q, k, v = (
            layer.qkv(layer.norm1(x))
            .view(1, len(ids), 3, layer.heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        q, k = rotate(q, c, s), rotate(k, c, s)
        if offset:
            k = torch.cat((cache[i][0], k), 2)
            v = torch.cat((cache[i][1], v), 2)
        updated.append((k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=not offset)
        x = x + layer.proj(a.transpose(1, 2).reshape_as(x))
        gate, value = layer.up(layer.norm2(x)).chunk(2, -1)
        x = x + layer.down(F.silu(gate) * value)
    return F.linear(model.norm(x[0, -1]), model.embed.weight), updated


@torch.inference_mode()
def generate(model, codec, prompt, limit=320):
    ids = codec.prefix(prompt)
    if len(ids) >= CONTEXT:
        raise ValueError("prompt too long")
    result = []
    cache = []
    for _ in range(min(limit, CONTEXT - len(ids))):
        logits, cache = advance(model, ids, cache)
        logits[[BOS, SEP, PAD]] = -torch.inf
        i = int(logits.argmax())
        if i == EOS:
            return codec.decode(result), True
        result.append(i)
        ids = [i]
    return codec.decode(result), False


def literal_edit(prompt):
    """Transparent non-neural baseline for the generator's explicit edit instruction."""
    _, sep, tail = prompt.partition("\nStarting program:\n")
    if not sep:
        return None
    match = re.fullmatch(
        r"(.+)\nSet ([A-Za-z_]\w*) to (\d+(?:\.\d+)?) mm and preserve the remaining relationships\.",
        tail,
        re.S,
    )
    if not match:
        return None
    code, key, value = match.groups()
    changed, n = re.subn(
        rf"^{re.escape(key)} = \d+(?:\.\d+)?$", f"{key} = {value}", code, flags=re.M
    )
    return changed if n == 1 else None


def score(code, expected, ended):
    # Never exec predictions. Parse the supported static subset and compare exact target geometry.
    from .import_cq import extract
    from .design import build, compare_shapes

    result = dict(
        ended=ended, exact=ended and code == expected, syntax=False, solid=False, geometry=False
    )
    if not ended:
        result["error"] = "length limit"
        return result
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "target.py"
        path.write_text(expected)
        target, _ = build(extract(path))
        try:
            tree = ast.parse(code)
            result["syntax"] = True
            if len(list(ast.walk(tree))) > 800 or any(
                isinstance(n, ast.Constant)
                and isinstance(n.value, (float, int))
                and (not math.isfinite(n.value) or abs(n.value) > 10000)
                for n in ast.walk(tree)
            ):
                raise ValueError("prediction outside pilot bounds")
            path.write_text(code)
            candidate, _ = build(extract(path))
            result["solid"] = bool(
                candidate.isValid() and len(candidate.Solids()) == 1 and candidate.Volume() > 0
            )
            check = compare_shapes(target, candidate)
            result["geometry"] = result["solid"] and check["ok"]
            if not result["geometry"]:
                result["error"] = check.get("error") or "invalid solid"
        except Exception as exc:
            result["error"] = (
                type(exc).__name__ + ": " + str(exc).splitlines()[0][:160]
                if str(exc)
                else type(exc).__name__
            )
    return result


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Decoder(Shape(**state["shape"]), CONTEXT)
    model.load_state_dict(state["weights"])
    return model.eval(), Codec(state["words"]), state["epoch"]


def reserve_dimensions(parts):
    # Keep each source and its edits together. Reserve the last two designs per training family.
    groups = {}
    for row in parts["train"]:
        base = row["id"].rsplit("-", 1)[0]
        groups.setdefault(row["family"], {}).setdefault(base, []).append(row)
    parts["train"] = []
    parts["interpolation"] = []
    for designs in groups.values():
        if len(designs) < 3:
            raise ValueError("insufficient designs")
        for i, rows in enumerate(designs.values()):
            if sorted(r["task"] for r in rows) != ["design", "edit", "edit"]:
                raise ValueError("incomplete design group")
            parts["train" if i < len(designs) - 2 else "interpolation"].extend(rows)


def train(data, out, epochs, seed, threads):
    if epochs < 1 or threads < 1:
        raise ValueError("positive epochs and threads required")
    raw = data.read_bytes()
    review = json.loads(REVIEW.read_text())
    parts = admitted(raw, review)
    reserve_dimensions(parts)
    if sorted(r["id"] for r in parts["train"]) != review["local_fit_ids"]:
        raise ValueError("unexpected training IDs")
    out.mkdir(parents=True, exist_ok=False)
    write_rows(
        out / "assignments.jsonl",
        [
            dict(id=r["id"], split=s, local_fit=s == "train")
            for s, rows in parts.items()
            for r in rows
        ],
    )
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    codec = Codec.fit(parts["train"])
    examples = {s: [codec.example(r) for r in rows] for s, rows in parts.items()}
    shape = Shape(3, 128, 4, 320, 260 + len(codec.words))
    model = Decoder(shape, CONTEXT)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, betas=(0.9, 0.95), weight_decay=0.01)
    checkpoint = out / "model.pt"
    start = time.monotonic()
    initial = epoch(model, examples["validation"])
    history = []
    best = math.inf
    for e in range(1, epochs + 1):
        opt.param_groups[0]["lr"] = 0.0002 + 0.0018 * (1 + math.cos(math.pi * (e - 1) / epochs)) / 2
        training = epoch(model, examples["train"], opt, rng)
        validation = epoch(model, examples["validation"])
        history.append(dict(epoch=e, train=training, validation=validation))
        print(e, round(training["loss"], 4), round(validation["loss"], 4), flush=True)
        state = dict(
            weights=model.state_dict(),
            shape=asdict(shape),
            words=codec.words,
            epoch=e,
            pairs_sha256=sha(raw),
        )
        if validation["loss"] < best:
            best = validation["loss"]
            torch.save(state, checkpoint)
    last = out / "last.pt"
    torch.save(state, last)
    elapsed = time.monotonic() - start
    model, codec, chosen = load(checkpoint)
    metrics = {s: epoch(model, ex) for s, ex in examples.items()}
    if not math.isclose(metrics["validation"]["loss"], best, rel_tol=1e-6):
        raise ValueError("reload mismatch")
    last_model, last_codec, last_epoch = load(last)
    if last_epoch != epochs:
        raise ValueError("wrong final epoch")
    final_metrics = {s: epoch(last_model, ex) for s, ex in examples.items()}
    torch.set_num_threads(1)
    groups = evaluate(model, codec, parts, out / "predictions.jsonl")
    final_groups = evaluate(last_model, last_codec, parts, out / "last-predictions.jsonl")
    write_json(
        out / "report.json",
        dict(
            scope="Local synthetic pilot only. Greedy generation on all interpolation and test rows and a training diagnostic subset. Literal baseline applies only to edits.",
            shape=asdict(shape),
            context=CONTEXT,
            parameters=sum(p.numel() for p in model.parameters()),
            torch=str(torch.__version__),
            seed=seed,
            threads=threads,
            epochs=epochs,
            selected_epoch=chosen,
            initial_validation=initial,
            history=history,
            metrics=metrics,
            generation=groups,
            final_epoch_diagnostic=dict(
                metrics=final_metrics,
                generation=final_groups,
                checkpoint_sha256=sha(last.read_bytes()),
            ),
            rows={s: len(r) for s, r in parts.items()},
            pairs_sha256=sha(raw),
            checkpoint_sha256=sha(checkpoint.read_bytes()),
            training_seconds=elapsed,
            total_seconds=time.monotonic() - start,
        ),
    )


def evaluate(model, codec, parts, destination):
    predictions = []
    for split in ("train", "interpolation", "test"):
        rows = parts[split]
        if split == "train":
            first = {}
            rows = [
                r
                for r in rows
                if first.setdefault(r["family"], r["id"].rsplit("-", 1)[0])
                == r["id"].rsplit("-", 1)[0]
            ]
        for r in rows:
            code, ended = generate(model, codec, r["prompt"])
            baseline = literal_edit(r["prompt"])
            predictions.append(
                dict(
                    id=r["id"],
                    split=split,
                    family=r["family"],
                    task=r["task"],
                    prediction=code,
                    literal_exact=baseline == r["completion"],
                    **score(code, r["completion"], ended),
                )
            )
    write_rows(destination, predictions)
    groups = {}
    for split in ("train", "interpolation", "test"):
        for task in ("design", "edit"):
            rows = [r for r in predictions if (r["split"], r["task"]) == (split, task)]
            groups[split + "_" + task] = dict(
                total=len(rows),
                **{
                    k: sum(r[k] for r in rows)
                    for k in ("ended", "syntax", "solid", "geometry", "exact", "literal_exact")
                },
            )
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    t.add_argument("data", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--epochs", type=int, default=32)
    t.add_argument("--seed", type=int, default=73)
    t.add_argument("--threads", type=int, default=3)
    g = sub.add_parser("generate")
    g.add_argument("checkpoint", type=Path)
    g.add_argument("prompt")
    a = p.parse_args()
    if a.action == "train":
        train(a.data, a.output, a.epochs, a.seed, a.threads)
    else:
        torch.set_num_threads(1)
        model, codec, _ = load(a.checkpoint)
        code, ended = generate(model, codec, a.prompt)
        print(json.dumps(dict(unverified_prediction=code, ended=ended), indent=2))


if __name__ == "__main__":
    main()
