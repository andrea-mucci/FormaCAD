"""Run one local base-model forward for each authorized Gen-62 case."""

import argparse
import os
from pathlib import Path
import time

from formacad.kernel.axial_program import require
from scripts import (
    aperture_predict as raw,
    check_readability as common,
    schedule_challenge,
    specialist_panel as panel,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=panel.GROUPS)
    parser.add_argument("label", choices=schedule_challenge.LABELS)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    if args.split in raw.CONFIRM:
        from scripts.select_specialist import verify_lock

        allowed = verify_lock(args.root)["allowed"]
        require(args.split in allowed.get(args.label, []), "prediction outside confirmation plan")
    else:
        require(not (args.root / "selection.json").exists(), "development closed")
        if args.label not in (*raw.BASE, raw.T1):
            require(args.split == "dev", "challenger development uses ordinary captures only")
            schedule_challenge.authorize_dev(args.root, args.label)
    start = time.monotonic()
    result = raw.predict(
        args.root, args.split, args.label, args.device, args.workers, protocol=panel
    )
    elapsed = time.monotonic() - start
    path = args.root / "predictions" / args.label / (args.split + ".time")
    if not path.exists():
        common.freeze(path, dict(seconds=elapsed, attempts=result["counts"]["n"]))
    print(args.split, result["counts"]["n"], round(elapsed, 2), flush=True)


if __name__ == "__main__":
    main()
