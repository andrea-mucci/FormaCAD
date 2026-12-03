"""Single-device causal training benchmark. No downloads or pretrained weights."""

import argparse
import gc
import json
import math
import platform
import random
import resource
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shape:
    layers: int
    width: int
    heads: int
    hidden: int
    vocab: int


SHAPES = {"smoke": Shape(2, 64, 4, 128, 256), "target": Shape(12, 768, 12, 2048, 16384)}


def stream(seed, size=65536):
    """Deterministic UTF-8 timing corpus. One byte per token."""
    rng = random.Random(seed)
    buf = bytearray()
    while len(buf) < size:
        w, d, t = rng.randint(30, 150), rng.randint(30, 120), rng.randint(3, 12)
        m, dia = rng.randint(5, 9), rng.randint(2, 6)
        buf.extend(
            (
                f"# plate {w} x {d} x {t} mm, margin {m}, diameter {dia}\n"
                f"w,d,t,m,dia={w},{d},{t},{m},{dia}\n"
                'part=(cq.Workplane("XY").box(w,d,t).faces(">Z").workplane()'
                ".rect(w-2*m,d-2*m,forConstruction=True).vertices().hole(dia))\n"
            ).encode()
        )
    return torch.tensor(list(buf[:size]), dtype=torch.long)


def rotate(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.heads = s.heads
        self.norm1 = nn.RMSNorm(s.width, eps=1e-5)
        self.norm2 = nn.RMSNorm(s.width, eps=1e-5)
        self.qkv = nn.Linear(s.width, 3 * s.width, bias=False)
        self.proj = nn.Linear(s.width, s.width, bias=False)
        self.up = nn.Linear(s.width, 2 * s.hidden, bias=False)
        self.down = nn.Linear(s.hidden, s.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        a = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True
        )
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        gate, value = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Decoder(nn.Module):
    def __init__(self, shape, context):
        super().__init__()
        self.embed = nn.Embedding(shape.vocab, shape.width)
        self.layers = nn.ModuleList(Block(shape) for _ in range(shape.layers))
        self.norm = nn.RMSNorm(shape.width, eps=1e-5)
        dim = shape.width // shape.heads
        freq = 10000 ** (-torch.arange(0, dim, 2).float() / dim)
        phase = torch.outer(torch.arange(context).float(), freq)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        x = self.embed(ids)
        t = ids.size(1)
        for layer in self.layers:
            x = layer(x, self.cos[:t], self.sin[:t])
        return F.linear(self.norm(x), self.embed.weight)


def verify_resume(path, model, opt, data, cursor, steps, config):
    """Save, advance one diagnostic step, restore from disk and repeat the step."""
    cuda = data.is_cuda
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if cuda else None,
            cursor=cursor,
            steps=steps,
            config=config,
        ),
        path,
    )

    def probe(pos):
        idx = (torch.arange(17, device=data.device) + pos) % len(data)
        batch = data[idx][None, :]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=cuda):
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits[0], batch[0, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=cuda):
            return loss.item(), model(batch[:, :-1]).float().cpu()

    before, expected = probe(cursor)
    opt.state.clear()
    gc.collect()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.pop("model"))
    opt.load_state_dict(state.pop("optimizer"))
    torch.set_rng_state(state["cpu_rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    if state["steps"] != steps or state["cursor"] != cursor:
        raise RuntimeError("checkpoint counters differ")
    after, actual = probe(state["cursor"])
    # The model has no dropout. Allow minor GPU rounding differences.
    if not math.isclose(before, after, rel_tol=1e-5, abs_tol=1e-6):
        raise RuntimeError("checkpoint replay loss differs")
    torch.testing.assert_close(
        actual, expected, rtol=0.01 if cuda else 1e-5, atol=0.02 if cuda else 1e-6
    )
    return {
        "verified": True,
        "bytes": path.stat().st_size,
        "probe_loss": after,
        "max_logit_difference": (actual - expected).abs().max().item(),
    }


def run(args):
    cuda = args.device == "cuda"
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA with BF16 is required for --device cuda. No CPU fallback.")
    target = args.preset == "target"
    context = args.context or (2048 if target and cuda else 128 if target else 64)
    batch = args.batch_size or (4 if target and cuda else 1 if target else 2)
    accum = args.accumulation or (16 if target and cuda else 1)
    if context < 16 or context > 2048:
        raise ValueError("context must be between 16 and 2048")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.output / "summary.json"
    if summary.exists() or (args.output / "checkpoint.pt").exists():
        raise FileExistsError("choose a fresh output directory for each run")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    shape = SHAPES[args.preset]
    model = Decoder(shape, context).to(args.device)
    data = stream(args.seed).to(args.device)
    decay, plain = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim > 1 and name != "embed.weight" else plain).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": plain, "weight_decay": 0.0}],
        lr=3e-4,
        betas=(0.9, 0.95),
        fused=cuda,
        foreach=False,
    )
    config = dict(
        preset=args.preset,
        shape=asdict(shape),
        context=context,
        batch_size=batch,
        accumulation=accum,
        seed=args.seed,
        threads=args.threads,
    )
    per_micro = context * batch
    per_step = per_micro * accum
    offsets = torch.arange(per_micro, device=args.device).view(batch, context)
    cursor = 0

    def advance(n):
        nonlocal cursor
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=args.device)
        used = 0
        while n_remaining := (n - used):
            count = min(per_micro, n_remaining)
            rows = math.ceil(count / context)
            idx = (offsets[:rows] + cursor) % len(data)
            labels = data[(idx + 1) % len(data)].flatten()[:count]
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=cuda):
                logits = model(data[idx]).flatten(0, 1)[:count]
                loss = F.cross_entropy(logits, labels, reduction="sum") / n
            loss.backward()
            total += loss.detach()
            del logits, loss
            cursor += count
            used += count
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return total.item()

    for _ in range(args.warmup):
        advance(per_step)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    done, losses = 0, []
    started = time.perf_counter()
    while done < args.tokens:
        n = min(per_step, args.tokens - done)
        loss = advance(n)
        if not math.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        losses.append(loss)
        done += n
        if len(losses) == 1 or len(losses) % 10 == 0:
            print(f"step={len(losses)} tokens={done} loss={loss:.5f}", file=sys.stderr, flush=True)
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() if cuda else None
    reserved = torch.cuda.max_memory_reserved() if cuda else None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        path = (args.output if args.keep_checkpoint else Path(tmp)) / "checkpoint.pt"
        replay = verify_resume(path, model, opt, data, cursor, len(losses) + args.warmup, config)
    report = dict(
        **config,
        device=args.device,
        device_name=torch.cuda.get_device_name() if cuda else platform.machine(),
        precision="bf16 autocast" if cuda else "fp32",
        parameters=sum(p.numel() for p in model.parameters()),
        versions=dict(
            torch=str(torch.__version__),
            python=platform.python_version(),
            cuda_build=torch.version.cuda,
        ),
        corpus="cyclic 65536-byte procedural CAD timing stream; byte IDs",
        tokens=done,
        tokens_per_second=done / elapsed,
        elapsed_seconds=elapsed,
        steps=len(losses),
        warmup_steps=args.warmup,
        excluded_warmup_tokens=args.warmup * per_step,
        optimizer="AdamW",
        first_loss=losses[0],
        last_loss=losses[-1],
        peak_rss_bytes=rss * (1 if sys.platform == "darwin" else 1024),
        peak_gpu_allocated_bytes=peak,
        peak_gpu_reserved_bytes=reserved,
        checkpoint_verified=True,
        checkpoint=dict(**replay, retained=args.keep_checkpoint),
    )
    pending = summary.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(summary)
    return report


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=SHAPES, default="smoke")
    p.add_argument("--tokens", type=positive, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=positive, default=4)
    p.add_argument("--context", type=positive)
    p.add_argument("--batch-size", type=positive)
    p.add_argument("--accumulation", type=positive)
    p.add_argument("--warmup", type=int, default=1, help="Excluded full optimizer steps")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--keep-checkpoint", action="store_true")
    args = p.parse_args(argv)
    if args.warmup < 0:
        p.error("--warmup must be nonnegative")
    return args


if __name__ == "__main__":
    print(json.dumps(run(parse()), indent=2))
