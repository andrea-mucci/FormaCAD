"""Single-GPU Phase 0 runner. Only PyTorch and the Python standard library are needed."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

from .forecast import estimate

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "results/cad/summary.json"
BATCHES = (1, 2, 4, 8)
REPEATS = 3


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def fingerprint():
    paths = [ROOT / "cadbench" / f"{m}.py" for m in ("train", "forecast", "runpod")]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def hardware(out, rehearsal):
    import torch

    if not hasattr(torch.nn, "RMSNorm") or not hasattr(
        torch.nn.functional, "scaled_dot_product_attention"
    ):
        raise RuntimeError(
            "Choose an official recent Runpod PyTorch template with RMSNorm and SDPA."
        )
    info = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda_build=torch.version.cuda,
        source_sha256=fingerprint(),
        rehearsal=rehearsal,
    )
    if rehearsal:
        return info
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expected exactly one visible CUDA GPU. Check nvidia-smi and the PyTorch template."
        )
    gpu = torch.cuda.get_device_properties(0)
    if (
        "RTX 4090" not in gpu.name
        or gpu.total_memory < 22 * 2**30
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Expected a BF16-capable 24 GB RTX 4090, found {gpu.name}.")
    if shutil.disk_usage(out).free < 4 * 2**30:
        raise RuntimeError("Free at least 4 GiB on the results disk for checkpoint verification.")
    info.update(
        gpu=gpu.name, vram_bytes=gpu.total_memory, capability=torch.cuda.get_device_capability(0)
    )
    info["capability"] = list(info["capability"])
    if shutil.which("nvidia-smi"):
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
    return info


def bundle(out):
    # Include only small measurement artifacts. Never include checkpoints or environment variables.
    files = (
        [p for p in out.glob("*.json")]
        + list(out.glob("*/summary.json"))
        + list(out.glob("*/train.log"))
    )
    if (out / "REPORT.md").exists():
        files.append(out / "REPORT.md")
    tmp = out / "results.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(out))
    tmp.replace(out / "results.zip")


def verified(r, rehearsal, batch, tokens, warmup):
    cpu = rehearsal
    expected = dict(
        preset="smoke" if cpu else "target",
        device="cpu" if cpu else "cuda",
        context=64 if cpu else 2048,
        parameters=98624 if cpu else 97536768,
        batch_size=batch,
        accumulation=(8 if cpu else 64) // batch,
        warmup_steps=warmup,
        tokens=tokens,
        checkpoint_verified=True,
    )
    speed = r.get("tokens_per_second", 0)
    if any(r.get(k) != v for k, v in expected.items()) or not math.isfinite(speed) or speed <= 0:
        raise ValueError("Unexpected configuration or incomplete timing result")
    if not cpu and (
        "RTX 4090" not in r["device_name"]
        or r["precision"] != "bf16 autocast"
        or not r["peak_gpu_allocated_bytes"]
    ):
        raise ValueError("Missing required GPU evidence")
    if not r["checkpoint"]["verified"]:
        raise ValueError("Checkpoint replay failed")
    return r


def trial(out, name, batch, tokens, warmup, cpu, allow_oom=False):
    folder = out / name
    folder.mkdir(exist_ok=True)
    path = folder / "summary.json"
    if path.exists():
        print("Reusing verified result", name, flush=True)
        return verified(read(path), cpu, batch, tokens, warmup)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "cadbench.train",
        "--device",
        "cpu" if cpu else "cuda",
        "--preset",
        "smoke" if cpu else "target",
        "--context",
        "64" if cpu else "2048",
        "--batch-size",
        str(batch),
        "--accumulation",
        str((8 if cpu else 64) // batch),
        "--warmup",
        str(warmup),
        "--tokens",
        str(tokens),
        "--output",
        str(folder),
    ]
    print(stamp(), name, "batch", batch, "timed tokens", tokens, flush=True)
    log = folder / "train.log"
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        tail = log.read_text(errors="replace")[-4000:]
        if allow_oom and ("CUDA out of memory" in tail or "torch.OutOfMemoryError" in tail):
            print("Skipping CUDA out-of-memory configuration", batch, flush=True)
            return None
        raise RuntimeError(f"{name} failed. See {log}\n{tail}")
    r = verified(read(path), cpu, batch, tokens, warmup)
    print(f"{name}: {r['tokens_per_second']:,.1f} tokens/s, checkpoint verified", flush=True)
    return r


def aggregate(repeats, batch, cpu, rate, cad):
    if len(repeats) != REPEATS:
        raise ValueError("Three complete trials required")
    for r in repeats:
        verified(r, cpu, batch, 1024 if cpu else 10_000_000, 2)
    ordered = sorted(repeats, key=lambda r: r["tokens_per_second"])
    speeds = [r["tokens_per_second"] for r in ordered]
    result = dict(
        status="rehearsal" if cpu else "complete",
        batch=batch,
        accumulation=(8 if cpu else 64) // batch,
        measured_tokens=sum(r["tokens"] for r in repeats),
        median_tokens_per_second=statistics.median(speeds),
        min_tokens_per_second=min(speeds),
        max_tokens_per_second=max(speeds),
        peak_allocated_bytes=max(r["peak_gpu_allocated_bytes"] or 0 for r in repeats),
        peak_reserved_bytes=max(r["peak_gpu_reserved_bytes"] or 0 for r in repeats),
        all_replays_verified=True,
        usd_per_hour=rate,
    )
    if not cpu:
        result["projection_2b"] = estimate(cad, ordered[1], gpu_rate=rate)["gpu"]
        result["projection_range_usd"] = [
            estimate(cad, r, gpu_rate=rate)["gpu"]["usd"] for r in (ordered[-1], ordered[0])
        ]
    return result


def report(out, result, sweep):
    cpu = result["status"] == "rehearsal"
    lines = [
        "# CPU workflow rehearsal" if cpu else "# RTX 4090 Phase 0 results",
        "",
        "This run used a tiny CPU model. It provides no GPU measurement."
        if cpu
        else "All three full trials passed checkpoint replay. Timings measure training on repeated procedural tokens. They do not establish CAD accuracy.",
        "",
        "| Microbatch | Timed tokens/s | Peak allocated GiB |",
        "|---:|---:|---:|",
    ]
    for b, r in sweep.items():
        lines.append(
            f"| {b} | {r['tokens_per_second']:,.0f} | {(r['peak_gpu_allocated_bytes'] or 0) / 2**30:.2f} |"
            if r
            else f"| {b} | Out of memory | — |"
        )
    lines += [
        "",
        f"Selected batch {result['batch']} with {result['accumulation']} accumulation steps.",
        f"Three repeats measured {result['measured_tokens']:,} tokens. Median throughput was {result['median_tokens_per_second']:,.0f} tokens/s (range {result['min_tokens_per_second']:,.0f}–{result['max_tokens_per_second']:,.0f}).",
    ]
    if not cpu:
        p = result["projection_2b"]
        lo, hi = result["projection_range_usd"]
        lines += [
            "",
            f"Peak PyTorch allocation was {result['peak_allocated_bytes'] / 2**30:.2f} GiB and peak reservation was {result['peak_reserved_bytes'] / 2**30:.2f} GiB.",
            f"At ${result['usd_per_hour']:.2f}/hour, a 2B-token run projects to {p['hours']:.2f} hours or ${p['usd']:.2f} (observed speed range ${lo:.2f}–${hi:.2f}). This includes a 25% time allowance.",
            f"The runner used approximately ${result['runner_compute_usd']:.2f} of compute across recorded sessions. Setup, idle time, storage, taxes and interrupted sessions can add charges. Check actual billing in Runpod.",
        ]
    lines += ["", "Download and verify results.zip. The runner does not stop or terminate a Pod."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def run(out, cpu, rate, max_batch):
    started = time.monotonic()
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A benchmark is already running in this directory")
        hw = hardware(out, cpu)
        hw["max_batch"] = max_batch
        meta = out / "hardware.json"
        if meta.exists() and read(meta) != hw:
            raise ValueError("Runtime or source changed. Use a fresh output directory.")
        dump(meta, hw)
        if (out / "summary.json").exists():
            summary = read(out / "summary.json")
            finished = out / "status.json"
            state = read(finished) if finished.exists() else {}
            state.update(state=summary["status"], stage="finished", updated_utc=stamp())
            dump(finished, state)
            bundle(out)
            print("Already complete.", out / "results.zip")
            return
        status = out / "status.json"
        previous = read(status).get("runner_seconds", 0) if status.exists() else 0

        def mark(state, stage):
            dump(
                status,
                dict(
                    state=state,
                    stage=stage,
                    updated_utc=stamp(),
                    runner_seconds=previous + time.monotonic() - started,
                ),
            )
            bundle(out)

        try:
            print(hw, flush=True)
            sweep = {}
            for b in BATCHES:
                if b > max_batch:
                    continue
                mark("running", f"sweep-{b}")
                sweep[b] = trial(out, f"sweep-{b}", b, 512 if cpu else 262144, 1, cpu, True)
            ok = [b for b in sweep if sweep[b]]
            if not ok:
                raise RuntimeError("No microbatch passed")
            selected = out / "selection.json"
            batch = (
                read(selected)["batch"]
                if selected.exists()
                else max(ok, key=lambda b: sweep[b]["tokens_per_second"])
            )
            if batch not in ok:
                raise RuntimeError(
                    "Previously selected batch unavailable. Start in a fresh directory."
                )
            dump(selected, dict(batch=batch, oom=[b for b in sweep if not sweep[b]]))
            repeats = []
            for n in range(1, REPEATS + 1):
                mark("running", f"repeat-{n}")
                repeats.append(
                    trial(out, f"repeat-{n}", batch, 1024 if cpu else 10_000_000, 2, cpu)
                )
            result = aggregate(repeats, batch, cpu, rate, read(CAD))
            if not cpu:
                result["runner_compute_usd"] = (previous + time.monotonic() - started) * rate / 3600
            report(out, result, sweep)
            dump(out / "summary.json", result)
            mark(result["status"], "finished")
            print((out / "REPORT.md").read_text(), out / "results.zip", flush=True)
        except BaseException as exc:
            mark("failed", str(exc)[-1200:])
            raise


def verify_archive(path):
    """Validate all three trials and recompute the median and forecast without a GPU."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or z.testzip() is not None:
            raise ValueError("Duplicate or damaged archive members")

        def get(name):
            return json.loads(z.read(name))

        if get("status.json")["state"] != "complete" or "REPORT.md" not in names:
            raise ValueError("Not a complete GPU result. Check status.json and the trial logs.")
        hw = get("hardware.json")
        if hw["rehearsal"] or "RTX 4090" not in hw["gpu"]:
            raise ValueError("Wrong hardware or CPU rehearsal")
        if hw["source_sha256"] != fingerprint():
            raise ValueError("Use the same release of the code that generated this archive")
        summary = get("summary.json")
        batch = get("selection.json")["batch"]
        if batch not in BATCHES:
            raise ValueError("Unexpected microbatch")
        repeats = [get(f"repeat-{i}/summary.json") for i in range(1, 4)]
        if any(
            r["device_name"] != hw["gpu"] or r["versions"]["torch"] != hw["torch"] for r in repeats
        ):
            raise ValueError("Trial hardware or torch version differs from manifest")
        expected = aggregate(repeats, batch, False, summary["usd_per_hour"], read(CAD))
        if any(summary.get(k) != v for k, v in expected.items()):
            raise ValueError("Report does not match trial summaries")
        return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "runs/4090")
    p.add_argument("--rate", type=float, default=0.89, help="Actual Pod compute price in USD/hour")
    p.add_argument("--detach", action="store_true", help="Run in background and log to runner.log")
    p.add_argument(
        "--cpu-rehearsal", action="store_true", help="Test orchestration only. No GPU estimates."
    )
    p.add_argument(
        "--verify",
        type=Path,
        help="Check a completed GPU results.zip locally and print recomputed metrics",
    )
    p.add_argument(
        "--max-batch",
        type=int,
        choices=BATCHES,
        default=8,
        help="Limit the microbatch sweep on a fresh run",
    )
    a = p.parse_args()
    if a.verify:
        try:
            print(json.dumps(verify_archive(a.verify), indent=2))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            p.error(str(exc))
        return
    if not math.isfinite(a.rate) or a.rate <= 0:
        p.error("Expected positive finite hourly rate")
    if a.cpu_rehearsal and a.output == ROOT / "runs/4090":
        p.error("Use a separate --output for rehearsal")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.detach:
        with (out / "runner.log").open("a") as f:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "cadbench.runpod",
                "--output",
                str(out),
                "--rate",
                str(a.rate),
                "--max-batch",
                str(a.max_batch),
            ]
            if a.cpu_rehearsal:
                cmd.append("--cpu-rehearsal")
            child = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(
            f"Started process {child.pid}. Check {out}/runner.log for hardware checks, progress and completion. The Pod stays billable."
        )
    else:
        run(out, a.cpu_rehearsal, a.rate, a.max_batch)


if __name__ == "__main__":
    main()
