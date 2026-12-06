"""Bounded tool planning for reviewed millimetre requests. All execution uses Gen-34."""

import argparse
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
from torch import nn

from . import mesh34, native34, tools34 as t
from .organic16 import unique

CAP = {
    "cadquery": {"step", "stl", "cq"},
    "occt": {"step", "stl", "ocp"},
    "freecad": {"step", "stl", "fcstd"},
    "openscad": {"stl", "scad"},
    "blender": {"stl", "blend"},
    "native": {"step", "fcstd", "cq"},
}
TOOLS = tuple(CAP)
ACTIONS = (*TOOLS, "ask", "stop", "accept")
COST = dict(cadquery=4.44, occt=4.04, freecad=2.58, openscad=0.33, blender=2.59, native=10.0)
ALIASES = (
    ("width", "x_span"),
    ("length", "y_span"),
    ("thickness", "z_span"),
    ("diameter", "bore_diameter"),
)
KEYS = sum(ALIASES, ())
VERSION = "formacad.planner35.v1"


def installed():
    if not all(shutil.which(x) for x in ("bwrap", "prlimit")):
        return set()
    found = set()
    if find_spec("cadquery") and find_spec("OCP"):
        found.update(("cadquery", "occt"))
        if Path("/snap/freecad/current/usr/lib/FreeCAD.so").is_file():
            found.update(("freecad", "native"))
    if shutil.which("openscad"):
        found.add("openscad")
    if shutil.which(mesh34.blender_binary()):
        found.add("blender")
    return found


def prepare(job):
    if (
        type(job) is not dict
        or set(job) - {"plate", "native", "need", "available", "seconds", "draft"}
        or len({"plate", "native"} & job.keys()) != 1
    ):
        raise ValueError("supply one plate or reviewed native request")
    native = "native" in job
    need = job.get("need", ["step"])
    available = job.get("available", list(TOOLS))
    costs = job.get("seconds", {})
    for items, allowed in [(need, set.union(*CAP.values())), (available, set(TOOLS))]:
        if type(items) is not list or any(type(x) is not str or x not in allowed for x in items):
            raise ValueError("unknown format or tool")
    if (
        not need
        or type(costs) is not dict
        or costs.keys() - CAP.keys()
        or any(type(v) not in (float, int) or not 0 < v <= 3600 for v in costs.values())
    ):
        raise ValueError(
            "expected required outputs and positive latency estimates up to 3600 seconds"
        )
    active = set(available)
    if not {"freecad", "cadquery"} <= active:
        active.discard("native")
    issue = None
    target = {}
    if "draft" in job:
        if native:
            raise ValueError("draft only supports plates")
        t.dimensions(job["draft"])
    if native:
        target = job["native"]
        if type(target) is not dict or not {"parameters", "features"} <= target.keys():
            issue = "Supply a reviewed feature graph with parameters and features."
    else:
        raw = job["plate"]
        if type(raw) is not dict or raw.keys() - set(KEYS):
            raise ValueError("unknown plate dimension")
        for field, aliases in zip(t.FIELDS, ALIASES, strict=True):
            values = [raw[k] for k in aliases if k in raw]
            if len(values) != 1 or values[0] is None:
                issue = (
                    f"What is the single intended {field} in mm? Use diameter zero for solid stock."
                )
                break
            target[field] = values[0]
        if not issue:
            try:
                target = t.dimensions(target)
            except ValueError as exc:
                issue = f"Please correct the dimensions in mm ({exc})."
    return dict(
        native=native, need=set(need), active=active, cost=COST | costs, issue=issue, target=target
    )


def continuations(s, a):
    """Costs for a second eligible tool covering the residual outputs."""
    remaining = s["need"] - CAP[a]
    return [
        s["cost"][k]
        for k in TOOLS
        if k in s["active"] and (k == "native") == s["native"] and remaining <= CAP[k]
    ]


def options(s, history):
    last = history[-1] if history else ""
    if not s["need"] and last == "passed":
        return ["accept", "stop"]
    if s["issue"]:
        return ["ask", "stop"]
    if len(history) >= 2 or last == "invalid":
        return ["stop"]
    return [
        k
        for k in TOOLS
        if k in s["active"]
        and (k == "native") == s["native"]
        and s["need"] & CAP[k]
        and (s["need"] <= CAP[k] or (not history and continuations(s, k)))
    ] + ["stop"]


def fixed(s, history):
    choices = options(s, history)

    def key(a):
        more = bool(s["need"] - CAP[a])
        cost = s["cost"][a]
        return more, cost + (min(continuations(s, a)) if more else 0), cost

    return min(choices[:-1], key=key) if choices[0] in TOOLS else choices[0]


def features(s, history):
    last = history[-1] if history else ""
    state = [
        bool(s["issue"]),
        len(history) / 2,
        last == "passed",
        last == "rejected",
        last == "execution_error",
        last == "invalid",
        not s["need"],
    ]
    rows = []
    for a in ACTIONS:
        cap = CAP.get(a, set())
        more = s["need"] - cap
        costs = continuations(s, a) if cap and more else []
        rows.append(
            [
                *state,
                bool(cap),
                a == "ask",
                a == "stop",
                a == "accept",
                a in s["active"],
                bool(cap) and (a == "native") == s["native"],
                not more,
                bool(cap & s["need"]),
                bool(costs),
                math.log1p(min(costs, default=0)) / 4,
                math.log1p(s["cost"].get(a, 0)) / 4,
            ]
        )
    return rows


class Policy(nn.Module):
    """Shared action scorer and learned plate source-key pointer logits."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(18, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        self.pointer = nn.Embedding(len(KEYS), 4)

    def forward(self, x):
        return self.score(x).squeeze(-1)

    def copy(self, plate):
        keys = list(plate)
        indices = self.pointer(torch.tensor([KEYS.index(k) for k in keys])).argmax(0).tolist()
        return {field: plate[keys[i]] for field, i in zip(t.FIELDS, indices, strict=True)}


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["schema"] != VERSION:
        raise ValueError("wrong planner version")
    model = Policy()
    model.load_state_dict(data["state"])
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("nonfinite weights")
    return model.eval()


@torch.no_grad()
def choose(model, s, history):
    if model is None:
        a = fixed(s, history)
        return dict(raw=a, action=a)
    scores = model(torch.tensor(features(s, history), dtype=torch.float32))
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite policy")
    ranked = [ACTIONS[i] for i in scores.argsort(descending=True).tolist()]
    allowed = options(s, history)
    return dict(raw=ranked[0], action=next(a for a in ranked if a in allowed))


def execute(model, job, root, *, fault=None):
    """Fault injection is for benchmarks only. The CLI never accepts a fault."""
    if fault not in (None, "dimension", "outage"):
        raise ValueError("unknown fault")
    s = prepare(job)
    s["active"] &= installed()
    root = Path(root).resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    start = time.monotonic()
    artifacts = []
    history = []
    result = dict(
        schema=VERSION,
        policy="fixed" if model is None else "learned",
        job=job,
        available=sorted(s["active"]),
        fault=fault,
        steps=[],
        accepted=None,
    )
    for i in range(3):
        step = choose(model, s, history)
        result["steps"].append(step)
        action = step["action"]
        if action == "ask":
            result["question"] = s["issue"]
            break
        if action == "stop":
            result["reason"] = (
                "Review required. Check capabilities, call budget and inspection logs."
            )
            break
        if action == "accept":
            result["accepted"] = artifacts
            break
        target = s["target"]
        proposal = target if model is None or s["native"] else model.copy(job["plate"])
        if proposal != target:
            step.update(action="stop", reason="argument mismatch")
            break
        before = time.monotonic()
        if i == 0 and fault == "outage":
            event = dict(status="execution_error", error="simulated unavailability")
        elif action == "native":
            try:
                trace = native34.execute(target, root / "native")
                event = trace["attempts"][0]
                if trace["accepted"]:
                    artifact = "native/" + trace["accepted"]
                elif event["status"] == "passed":
                    raise ValueError("missing native approval")
            except (ValueError, TypeError) as exc:
                event = dict(status="invalid", error=str(exc))
        else:
            if i == 0 and "draft" in job:
                proposal = t.dimensions(job["draft"])
            if i == 0 and fault == "dimension":
                proposal = dict(target, diameter=0 if target["diameter"] else 2)
            event = t.attempt(action, proposal, target, root, i + 1)
            if event["status"] == "passed":
                if event["inspection"]["ok"] is not True or event["inspection"]["errors"]:
                    raise ValueError("inconsistent inspection")
                if proposal != target:
                    event.update(
                        status="rejected", reason="Editable dimensions differ from the request"
                    )
                else:
                    artifact = event["directory"]
        step.update(event=event, seconds=time.monotonic() - before)
        status = event["status"]
        history.append(status)
        if status == "passed":
            artifacts.append(artifact)
            s["need"] -= CAP[action]
        elif status == "execution_error":
            s["active"].discard(action)
        elif status == "rejected" and proposal == target:
            history[-1] = "invalid"  # no new evidence for repeating identical geometry
        step["remaining"] = sorted(s["need"])
        t.save(root / f"call-{i + 1}.json", step)
    result["seconds"] = time.monotonic() - start
    t.save(root / "plan.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path)
    group.add_argument("--fixed", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    result = execute(
        load(a.model) if a.model else None,
        json.loads(a.request.read_text(), object_pairs_hook=unique),
        a.output,
    )
    print(result["accepted"] or result.get("question", "Stopped for review. See plan.json."))
    return int(not result["accepted"])


if __name__ == "__main__":
    raise SystemExit(main())
