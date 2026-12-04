"""Join the single-solid and scene evidence by verified source identity."""

import argparse
import json
from pathlib import Path
from .fixtures import write_json
from .phase1 import fingerprint
from .geometry import MM, REL_VOLUME


def require(ok, message):
    if not ok:
        raise ValueError(message)


def combine(single, scenes):
    def load(path):
        return json.loads(path.read_text())

    inventory = load(single / "coverage.json")
    comparison = load(single / "comparison.json")
    replay = load(single / "roundtrip.json")["records"]
    qualified = load(single / "qualification.json")["records"]
    multi = load(scenes / "report.json")
    require(
        inventory["inventory_sha256"]
        == comparison["inventory_sha256"]
        == multi["inventory_sha256"],
        "different inventories",
    )

    def key(r):
        return r["path"], r["sha256"]

    entries = {key(r): r for r in inventory["records"]}
    require(len(entries) == len(inventory["records"]), "duplicate source")
    accepted = {}
    counts = {"single": 0, "scene": 0, "components": 0, "scene_checks": 0}
    audit = {key(r): r for r in qualified}
    singles = comparison["records"]
    require(len(replay) == 2 * len(singles), "missing exports")
    for i, r in enumerate(singles):
        k = key(r)
        require(
            k in entries and k not in accepted and entries[k]["status"] == "translated",
            "invalid single identity",
        )
        require(
            r["grade"] in ("A", "B") and r["passed"] == r["checks"] > 0, "failed reconstruction"
        )
        if r.get("history_scope") in ("original_constraints", "profile_snapshot"):
            require(
                k in audit and audit[k]["grade"] == r["grade"] and not audit[k]["downgraded"],
                "missing qualification",
            )
        for export, name in zip(
            replay[2 * i : 2 * i + 2], ("part.py", "native/part.FCStd"), strict=True
        ):
            path = single / "converted" / f"{i:05d}" / name
            require(
                export["ok"]
                and export["passed"] == 1 + len(r["tested_patches"])
                and export["sha256"] == fingerprint(path),
                "invalid reimport evidence",
            )
        accepted[k] = "single " + r["grade"]
        counts["single"] += 1
    for r in multi["records"]:
        k = key(r)
        require(
            k in entries and k not in accepted and entries[k]["status"] == "rejected",
            "duplicate or unknown scene",
        )
        folder = scenes / Path(r["path"]).stem
        scene = load(folder / "scene.json")
        require(scene["sha256"] == r["sha256"] and scene["kind"] == r["kind"], "wrong scene")
        require(
            fingerprint(folder / "scene.FCStd") == r["native_sha256"]
            and fingerprint(folder / "nominal.step") == r["step_sha256"],
            "changed export",
        )
        names = {p["name"] for p in scene["parts"]}
        require(len(names) == len(scene["parts"]) == r["components"] >= 2, "ambiguous instances")
        states = ["nominal", "move"] + ([] if r["kind"] == "rigid" else ["resize"])
        expected = {(n, s, f) for n in names for s in states for f in ("native", "step")}
        for c in r["checks"]:
            identity = c["component"], c["state"], c["format"]
            require(
                identity in expected
                and 0 <= c["relative_difference"] <= REL_VOLUME
                and 0 <= c["max_bound_error_mm"] <= MM,
                "invalid scene comparison",
            )
            expected.remove(identity)
        require(not expected, "missing scene comparisons")
        accepted[k] = "placed scene"
        counts["scene"] += 1
        counts["components"] += len(names)
        counts["scene_checks"] += len(r["checks"])
    rows = [
        dict(
            source=r["source"],
            path=r["path"],
            sha256=r["sha256"],
            result=accepted.get(k, "unmatched"),
        )
        for k, r in entries.items()
    ]
    return dict(
        inventory_sha256=inventory["inventory_sha256"],
        total=len(entries),
        matched=len(accepted),
        unmatched=len(entries) - len(accepted),
        **counts,
        training_approved=False,
        scope="Saved solid geometry or all placed components. Scene matches carry no single-part grade or joint-motion claim. Partial surface results excluded.",
        records=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("single", "scenes", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    report = combine(a.single, a.scenes)
    write_json(a.output, report)
    print({k: v for k, v in report.items() if isinstance(v, int)})


if __name__ == "__main__":
    main()
