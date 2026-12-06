"""Controlled topology stress test with known axial bores and uncertain speckles."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import organic16, organic37_benchmark, organic37_capture, topology38


def fixture(tunnels, defect):
    z, x, y = np.indices((32,) * 3) - 15.5
    r = 13 + 1.3 * np.cos(np.arctan2(y, x) * 4) + np.cos(z * 0.35)
    p = ((np.hypot(x, y) <= r) & (abs(z) < 10)).astype(float)
    for cx in ((), (0,), (-6, 6))[tunnels]:
        p[np.hypot(x - cx, y) < 3] = 0
    if defect == "island":
        p[1:3, 1:3, 1:3] = 0.72
    elif defect == "bubble":
        p[15:17, 15:17, 23:25] = 0.23
    elif defect != "clean":
        raise ValueError("unknown defect")
    return p


def run(output):
    output.mkdir(parents=True)
    rows = []
    for count in range(3):
        for defect in ("clean", "bubble", "island"):
            folder = output / f"{count}-{defect}"
            folder.mkdir()
            source = folder / "field.npz"
            np.savez(
                source,
                probability_zxy=fixture(count, defect),
                center_mm=[0, 0, 0],
                span_mm=[48, 48, 32],
                available_xyz=[False] * 3,
                weights_sha256="0" * 64,
                advisory_only=True,
            )
            for method, convert in (
                ("prior", organic37_capture.convert),
                ("multiscale", topology38.convert),
            ):
                dest = folder / method
                row = dict(method=method, tunnels=count, defect=defect)
                try:
                    decision = convert(source, dest, budget=384)
                except ValueError as exc:
                    if method != "prior":
                        raise
                    decision = dict(reason=str(exc))
                row.update(
                    predicted=decision.get("predicted_tunnels"), reason=decision.get("reason")
                )
                if decision.get("candidate"):
                    row["edit"] = organic37_benchmark.exercise(dest)
                rows.append(row)
                organic16.write(folder / f"{method}.json", row)
    organic16.write(output / "results.json", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
