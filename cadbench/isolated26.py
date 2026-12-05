"""Run a potentially expensive optional loft in a disposable CAD process."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .organic16_mesh import check


def generate(recipe, folder, expected_genus, seconds):
    check(type(seconds) is int and seconds > 0, "expected positive loft timeout")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        root = Path(tmp)
        (root / "request.json").write_text(json.dumps([recipe, expected_genus], allow_nan=False))
        try:
            result = subprocess.run(
                [sys.executable, "-m", "cadbench.isolated26", str(root)],
                timeout=seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"loft exceeded {seconds} seconds") from exc
        if result.returncode:
            if (root / "refusal.txt").exists():
                raise ValueError((root / "refusal.txt").read_text())
            if result.returncode < 0:
                raise ValueError(f"loft worker terminated by signal {-result.returncode}")
            result.check_returncode()
        mesh = np.load(root / "mesh.npy", allow_pickle=False)
        genus = json.loads((root / "cad/checks.json").read_text())["genus"]
        check(genus == expected_genus, "isolated loft changed tunnel count")
        (root / "cad").rename(folder)
        return mesh, genus


if __name__ == "__main__":
    from . import loft26

    root = Path(sys.argv[1])
    recipe, expected = json.loads((root / "request.json").read_text())
    try:
        mesh, _ = loft26.generate(recipe, root / "cad", expected)
    except ValueError as exc:
        (root / "refusal.txt").write_text(str(exc)[:240])
        sys.exit(2)
    np.save(root / "mesh.npy", mesh, allow_pickle=False)
