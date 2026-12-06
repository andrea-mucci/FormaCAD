"""Exercise recipe recovery followed by an edit, including independent STEP round trips."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import joint30 as j, multi29 as m, organic28
from .organic16_mesh import check


def benchmark(bundle, output, count, refine=False):
    check(1 <= count <= 64, "choose one to 64 designs")
    output.mkdir(parents=True)
    rows = []
    for i in range(count):
        source = dict(organic28.design(3000000 + i), lobes=9 + i % 2)
        _, obs = organic28.sample(source)
        action = int(source["channels"] == source["through"])
        instruction = m.SHIFT[action]
        wanted = m.target(action, source["channels"], source["through"])
        folder = output / f"shape-{i:03}"
        draft = folder / "draft"
        row = {"draft_step": False, "edit_step": False}
        try:
            record = j.reconstruct(bundle[0], obs, draft, True, refine)
            row.update(draft_step=True, draft_volume_error=record["step"]["relative_volume_error"])
            r = record["recipe"]
            row["source_counts_match"] = all(r[k] == source[k] for k in ("channels", "through"))
            with np.load(draft / "observations.npz", allow_pickle=False) as regenerated:
                report = m.validated_edit(
                    record,
                    regenerated,
                    folder / "edit",
                    True,
                    lambda a, r: j.predict(bundle, a, instruction, r),
                )
            row["status"] = report["status"]
            if report["status"] == "proposal":
                row.update(
                    edit_step=True,
                    edit_volume_error=report["step"]["relative_volume_error"],
                    final_counts_match=r["channels"] == source["channels"]
                    and report["step"]["through"] == wanted,
                )
        except (ValueError, RuntimeError) as exc:
            row["status"] = "failed"
            (output / f"error-{i:03}.txt").write_text(str(exc))
        rows.append(row)
        print(i, row, flush=True)
        (output / "summary.json").write_text(
            json.dumps(dict(size=bundle[0].size, refined=refine, examples=rows), indent=2) + "\n"
        )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    benchmark(j.load(args.weights), args.output, args.count, args.refine)
