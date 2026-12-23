"""Private run journals and one-use sealed runs. Model feedback cannot see hidden tests."""

import json
import os
from hashlib import sha256
from pathlib import Path
from time import monotonic

from formacad.assist.client import Blocked, private
from formacad.assist.loop import draft, failed, solve
from formacad.assist.prompt import system
from .score import score, summary
from formacad.verify.requirements import forecast


def fingerprint(folder):
    root = Path(__file__).resolve().parents[2]
    base = root / "formacad"
    files = [
        f
        for name in ("fdl", "compile", "verify", "assist", "bench")
        for f in (base / name).glob("*.py")
    ]
    files.extend([base / "inspect" / "sandbox.py", *list((root / "scripts").glob("m1*.py"))])
    files.extend((base / "fcl").rglob("*.py"))
    hashes = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in files}
    for path in (
        "development.jsonl",
        "sealed.jsonl",
        "oracles/development.jsonl",
        "oracles/sealed.jsonl",
    ):
        hashes[path] = sha256((folder / path).read_bytes()).hexdigest()
    for arm in ("B", "D"):
        hashes["prompt-" + arm] = sha256(system(arm).encode()).hexdigest()
    return hashes


def seal(folder, reviewed, preflight, *, development=False):
    if reviewed < 10 or any(
        preflight[s]["positive"] < 5 * n or preflight[s]["positive"] != preflight[s]["negative"]
        for s, n in (("development", 40), ("sealed", 60))
    ):
        raise Blocked("owner review and verified check witnesses required")
    name = "development.lock" if development else "m1.lock"
    if development and (folder / "m1.lock").exists():
        raise Blocked("already sealed")
    with (private(folder) / name).open("w" if development else "x") as f:
        json.dump(
            {"reviewed": reviewed, "witnesses": preflight, "files": fingerprint(folder)},
            f,
            sort_keys=True,
        )


def verify_lock(folder, split="sealed"):
    name = (
        "development.lock"
        if split == "development" and not (folder / "m1.lock").exists()
        else "m1.lock"
    )
    data = json.loads((folder / name).read_text())
    if data["files"] != fingerprint(folder) or data["reviewed"] < 10:
        raise Blocked("M1 seal mismatch")


def baselines(row, adapter, bank):
    results = {}
    for arm in ("refuse", "nearest", "fcl"):
        if arm == "fcl" and row["object_type"] != "gear_pair":
            continue
        histories = []
        previous = None
        for turn in range(1, len(row["turns"]) + 1):
            view = {"turns": row["turns"][:turn]}
            start = monotonic()
            try:
                if arm == "nearest":
                    doc = adapter.nearest(view, bank, turn)
                    doc["history"] = previous["history"] if previous else []
                    state = draft(
                        " ".join(view["turns"]), json.dumps(doc), previous=previous, baseline=True
                    )
                    previous = state.get("document")
                else:
                    state = adapter.refuse() if arm == "refuse" else adapter.fcl(view)
                    state["passed"] = bool(state["shapes"])
            except Exception as e:
                state = {"errors": [failed("baseline", e)]}
            state["elapsed"] = monotonic() - start
            histories.append([state])
        results[arm] = score(row, histories)
        if arm == "nearest":
            for (s,) in histories:
                if s.get("passed") and forecast(s["document"]["checks"]):
                    s["passed"] = False
            results["nearest_gated"] = score(row, histories)
    return results


def route_scores(row, client, route):
    histories = []
    previous = None
    for end in range(1, len(row["turns"]) + 1):
        try:
            attempts = solve(client, " ".join(row["turns"][:end]), route=route, previous=previous)
        except Blocked as exc:
            histories.append(
                getattr(exc, "partial", []) + [{"errors": [failed("interrupted", exc)]}]
            )
            exc.histories = histories
            raise
        except Exception as exc:
            attempts = [{"errors": [failed("generation", exc)]}]
        histories.append(attempts)
        state = attempts[-1]
        previous = state.get("document")
        if not state.get("design"):
            break
    results = {("B2" if route == "B" else "D"): score(row, histories)}
    if route == "B":
        results["B1"] = score(row, histories, first=True)
    return results


def run(folder, split, route, rows, *, adapter=None, client=None, run_name="trial"):
    if split not in ("development", "sealed") or route not in ("A", "B", "D"):
        raise ValueError("unknown run")
    folder = private(folder)
    if (client is None) != (route == "A"):
        raise ValueError("a client is required for B/D only")
    if split == "sealed" or client:
        verify_lock(folder, split)
        verified = [
            json.loads(line) for line in (folder / (split + ".jsonl")).read_text().splitlines()
        ]
        if rows != verified:
            raise Blocked("panel changed")
    if client:
        for row in rows:
            if row.get("hosted") is not True:
                raise Blocked("local-only request")
            for end in range(1, len(row["turns"]) + 1):
                client.authorize(" ".join(row["turns"][:end]), split)
    if route == "D":
        from formacad.inspect.sandbox import cad_ready

        if not cad_ready():
            raise Blocked("D unavailable")
    if not run_name.isalnum():
        raise ValueError("invalid run name")
    label = "sealed" if split == "sealed" else "dev-" + run_name
    model = client.vendor if client else "baseline"
    # The exclusive directory reserves this run, even across a crash.
    journal = folder / (label + "-" + model + "-" + route)
    journal.mkdir(mode=0o700)
    if client:
        client.reserve(split, route, journal)
    bank = adapter.examples(folder) if route == "A" else None
    data = {}
    for i, row in enumerate(rows):
        with (journal / f"{i:04d}.json").open("x") as f:
            try:
                outcome = (
                    baselines(row, adapter, bank)
                    if route == "A"
                    else route_scores(row, client, route)
                )
            except Blocked as exc:
                # Preserve the interrupted request as an unsuccessful observation.
                outcome = {
                    arm: score(row, getattr(exc, "histories", []), first=arm == "B1")
                    for arm in (("B1", "B2") if route == "B" else (route,))
                }
                json.dump({"interrupted": True, "outcome": outcome}, f)
                raise
            json.dump(outcome, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        for arm, result in outcome.items():
            data.setdefault(arm, []).append(result)
    aggregates = {arm: summary(results) for arm, results in data.items()}
    (journal / "summary.json").write_text(json.dumps(aggregates, indent=2))
    return aggregates
