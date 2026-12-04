"""Ask Sketcher for solved curves, then construct the solid independently in CadQuery."""

import json
from pathlib import Path
import subprocess
import tempfile


def solved_solid(node, params):
    from .advanced import profile_solid
    from .solver_schema import validate

    validate(node, params)
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        request, result = Path(tmp) / "request.json", Path(tmp) / "loops.json"
        request.write_text(
            json.dumps(dict(nodes=[node], final=node["id"], parameters=params), allow_nan=False)
        )
        proc = subprocess.run(
            [root / "scripts/freecad-python", root / "cadbench/solve_profile.py", request, result],
            capture_output=True,
            timeout=45,
        )
        if proc.returncode or not result.exists():
            raise ValueError(
                "Sketcher solve failed: "
                + (proc.stderr or proc.stdout)[-700:].decode(errors="replace")
            )
        loops = json.loads(result.read_text())
    amount = params["Pad_Length"] if node["op"] == "extrude" else 360
    return profile_solid(node["op"], loops, node["plane"], amount, (0, 0, 0))
