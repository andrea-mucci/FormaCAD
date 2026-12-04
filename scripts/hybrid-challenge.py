"""Freeze independently worded prompts and validate their manually specified targets."""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.hybrid_data import normalize, check, worker, write_rows  # noqa: E402


def cases():
    for i, line in enumerate((ROOT / "results/hybrid/challenge.txt").read_text().splitlines()):
        recipe, prompt = line.split(" | ")
        tokens = ["@" + x if x.isdigit() else x for x in recipe.split()]
        text, values = normalize(prompt)
        k = len(values) - 1
        v = round(values[k] + 0.35, 6)
        yield dict(
            id=f"c{i:03d}",
            split="challenge",
            family="/".join(t for t in tokens if not t.startswith("@")),
            prompt=prompt,
            text=text,
            values=values,
            tokens=tokens,
            edits=[{f"p{k}": v}],
            edit_request=f"Set @{k} to {v} mm",
            source="manually specified project challenge",
            training_approved=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    root = p.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    worker()
    rows = list(cases())
    write_rows(root / "requests.jsonl", rows)
    write_rows(root / "checked.jsonl", (check((root, r)) for r in rows))
