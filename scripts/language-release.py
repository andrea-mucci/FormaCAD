"""Package the language data or verify a distributed checkpoint and its recorded decisions."""

import argparse
import math
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import hybrid_model  # noqa: E402
from cadbench.hybrid_eval import RESULTS as OLD, read, rows, index  # noqa: E402
from cadbench.language import (  # noqa: E402
    RESULTS,
    RUN,
    WEIGHTS,
    checked_file,
    choose,
    decide,
    digest,
    inspect_prompt,
    load_policy,
    original,
)
from cadbench.language_eval import blind, summary, verified  # noqa: E402


def package(run, out):
    evidence = index(rows(run / "blind/native/records.jsonl"))
    targets = {r["id"]: r for r in blind() if r["tokens"] is not None}
    if evidence.keys() != targets.keys():
        raise ValueError("incomplete native run")
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "README.md",
            """# CAD language data

Use only rows marked train in fit.jsonl to fit the local experiment. Its validation rows select a checkpoint. The separate calibration file sets the clarification threshold. Each group of five descriptions shares one original design. The permutation maps new measurement slots to the original order. Broader training approval remains false.

Reserve blind.jsonl for evaluation. A separate AI author wrote these requests within the project. Forty have a reference recipe and edit. Sixteen require clarification or rejection. Never fit on them. The companion project contains the full methods and scripts.

For each supported test ID, references contains the editable FreeCAD reference, CadQuery program, graph, feature mapping and two STEP states. These are targets. Open part.FCStd and edit Dimensions.Param_pN for slot @N. Compare against edit-0.step. Evidence records the native and STEP checks. The CAD paths share OCCT. No physical printability checks were made.
""",
        )
        z.write(RESULTS / "blind.jsonl", "blind.jsonl")
        z.write(RESULTS / "BLIND.md", "BLIND.md")
        z.write(run / "manifest.json", "manifest.json")
        z.write(run / "blind/native/records.jsonl", "evidence.jsonl")
        for key in ("fit", "calibration"):
            z.write(checked_file(run, key), key + ".jsonl")
        for key, r in targets.items():
            verified(r, evidence)
            e = evidence[key]
            folder = run / "blind/native" / key
            hashes = {
                "part.FCStd": e["native_sha256"],
                "part.py": e["program_sha256"],
                **{c["step"]: c["sha256"] for c in e["checks"]},
            }
            for name, expected in hashes.items():
                if digest((folder / name).read_bytes()) != expected:
                    raise ValueError("changed CAD file")
            for name in (*hashes, "design.json", "native.json"):
                z.write(folder / name, f"references/{key}/{name}")
    print(out)


def verify():
    predictor, policy = load_policy(WEIGHTS, RESULTS / "policy.json")
    baseline = ROOT / "weights/hybrid.pt"
    if digest(baseline.read_bytes()) != read(OLD / "model.json")["checkpoint_sha256"]:
        raise ValueError("baseline mismatch")
    old = hybrid_model.load(baseline)
    stats = read(RESULTS / "summary.json")
    if digest((RESULTS / "scores.jsonl").read_bytes()) != stats["scores_sha256"]:
        raise ValueError("score digest mismatch")
    expected = choose(rows(RESULTS / "calibration-scores.jsonl"))
    if any(policy[k] != v for k, v in expected.items()):
        raise ValueError("calibration mismatch")
    targets = index(
        [r for r in original() if r["split"] not in ("train", "validation")] + list(blind())
    )
    evidence = index(rows(OLD / "evidence.jsonl") + rows(RESULTS / "native.jsonl"))
    scores = rows(RESULTS / "scores.jsonl")
    if index(scores).keys() != targets.keys():
        raise ValueError("incomplete scores")
    for s in scores:
        r = targets[s["id"]]
        if any(r.get(k) != s[k] for k in ("tokens", "prompt", "split", "edit_request")):
            raise ValueError("changed target")
        if r["tokens"] is not None:
            verified(r, evidence)
        pred = decide(inspect_prompt(predictor, r["prompt"]), policy)
        first = old.predict(pred["text"]) if "text" in pred else []
        if (
            first != s["v1"]
            or any(pred[k] != s["v2"][k] for k in ("tokens", "accept", "issues"))
            or not math.isclose(pred["confidence"], s["v2"]["confidence"], abs_tol=1e-5)
        ):
            raise ValueError("decision mismatch " + r["id"])
    for split in {s["split"] for s in scores}:
        if summary([s for s in scores if s["split"] == split]) != stats["groups"][split]:
            raise ValueError("summary mismatch")
    print(
        f"Replayed both networks and checked decisions on {len(scores)} requests. Geometry and retrieval were not rerun."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, help="create a fresh archive from a completed local run")
    p.add_argument("--run", type=Path, default=RUN)
    a = p.parse_args()
    if a.package:
        package(a.run, a.package)
    else:
        verify()
