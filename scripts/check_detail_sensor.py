"""Compare the CUDA measurement bank and image normalization to CPU inference."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from formacad.data import readable
from formacad.data.private_io import disable_crash_dumps
from formacad.models import program
from scripts.train_decoders import Ledger
from scripts import train_detail as training


def check(source, output):
    disable_crash_dumps()
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(output / "gpu-seconds", training.LIMIT)
        with np.load(readable._path(source, 0), allow_pickle=False) as data:
            arrays = {key: data[key] for key in readable.CAMERA_FIELDS}
        observations = [
            readable.noisy({k: v[i, i % 2] for k, v in arrays.items()}, [5865, i])
            for i in range(readable.SHARD)
        ]
        expected = [
            np.stack(column)
            for column in zip(*(program._input(obs) for obs in observations), strict=True)
        ]
        inputs = [
            np.stack([np.concatenate([obs[key], obs["negative_" + key]]) for obs in observations])
            for key in ("depth_mm", "mask")
        ]
        inputs.extend(
            np.stack([obs[k] for obs in observations]).astype("f4")
            for k in ("center_mm", "pitch_mm")
        )
        with ledger.charge():
            actual = [
                v.cpu().numpy()
                for v in training.measured(*(torch.as_tensor(x, device="cuda") for x in inputs), 8)
            ]
        ledger.settle()
        result = dict(n=len(observations), ledger=ledger.used)
        for key, a, b, tol in zip(
            ("pixels", "bank", "hints", "anchors"),
            actual,
            expected,
            (0.001, 0.0001, 0, 0.0001),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, rtol=0, atol=tol)
            result[key] = float(np.nanmax(abs(a - b)))
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.source, args.output)
