"""Translate measured work into explicit scenarios. Do not infer CUDA speed from CPU."""

import argparse
import json
import math
from pathlib import Path


def estimate(
    cad,
    gpu=None,
    workers=16,
    utilization=0.8,
    cpu_rate=0.75,
    gpu_rate=0.89,
    overhead=1.25,
    parts=1000000,
    tokens=2000000000,
):
    if (
        workers < 1
        or not 0 < utilization <= 1
        or min(cpu_rate, gpu_rate) < 0
        or overhead < 1
        or parts < 1
        or tokens < 1
    ):
        raise ValueError("Invalid capacity, utilization, workload or price")
    if not cad.get("accepted") or cad.get("freecad_exit") != 0:
        raise ValueError("A completed CAD run with accepted parts is required")
    cpu_hours = cad["cpu_seconds_per_accepted"] * parts / (workers * utilization * 3600)
    result = dict(
        scope="Simple fixture scenario only. Excludes broader imports, slicing, storage, engineering and retries outside the observed run.",
        parts=parts,
        workers=workers,
        utilization=utilization,
        server_hours=cpu_hours,
        server_usd=cpu_hours * cpu_rate,
        estimated_native_and_step_gb=cad["total_artifact_bytes"] * parts / cad["accepted"] / 1e9,
        gpu=None,
        gpu_status="Pending target CUDA timing. CPU speed is not a GPU estimate.",
    )
    if gpu is not None:
        if not (
            gpu.get("device") == "cuda"
            and gpu.get("parameters") == 97536768
            and gpu.get("context") == 2048
            and gpu.get("checkpoint_verified")
            and gpu.get("tokens", 0) >= 10000000
            and gpu.get("warmup_steps", 0) > 0
            and math.isfinite(gpu["tokens_per_second"])
            and gpu["tokens_per_second"] > 0
        ):
            raise ValueError(
                "Supply a warmed, replay-verified 10M-token CUDA target run at context 2048"
            )
        hours = tokens / gpu["tokens_per_second"] * overhead / 3600
        result.update(
            gpu=dict(tokens=tokens, overhead=overhead, hours=hours, usd=hours * gpu_rate),
            gpu_status="Single-run timing extrapolation. Repeat on target hardware.",
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cad", type=Path, required=True)
    p.add_argument("--gpu", type=Path)
    for key, default in dict(
        workers=16,
        utilization=0.8,
        cpu_rate=0.75,
        gpu_rate=0.89,
        overhead=1.25,
        parts=1000000,
        tokens=2000000000,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    opts = vars(p.parse_args())
    for k in ("cad", "gpu"):
        if opts[k]:
            opts[k] = json.loads(opts[k].read_text())
    print(json.dumps(estimate(**opts), indent=2, allow_nan=False))
