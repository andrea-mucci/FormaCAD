"""Deterministic revisions and explicit checks for edits to a parametric design."""

import hashlib
import json
from copy import deepcopy
from math import isfinite, ulp

from .expr import resolve


def digest(document) -> str:
    """Hash the complete JSON revision. Object key order carries no meaning."""
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(b"FDL/1.0\0" + canonical.encode("utf8")).hexdigest()


def record(before: dict, after: dict) -> dict:
    """Attach the predecessor and the transitive numerical changes to an edit."""
    history = before["history"]
    if type(history) is not list or digest(history) != digest(after["history"]):
        raise ValueError("a draft must preserve its previous history")
    old, new = resolve(before["params"]), resolve(after["params"])
    changed = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))
    rev = deepcopy(after)
    rev["history"].append({"parent": digest(before), "changed": changed})
    return rev


def edit(document: dict, changes: dict, *, parent: str) -> dict:
    """Update literal values only. A stale base or an invalid graph cancels the edit."""
    if parent != digest(document):
        raise ValueError("stale revision")
    if type(changes) is not dict or not changes:
        raise ValueError("expected literal changes")
    updated = deepcopy(document)
    for name, value in changes.items():
        row = updated["params"].get(name)
        if not isinstance(row, dict) or "value" not in row:
            raise ValueError("edit the driving parameter, preserving its dependent formula")
        row["value"] = value
    result = record(document, updated)
    if not result["history"][-1]["changed"]:
        raise ValueError("no numerical change")
    return result


def compare(before, after, nominal, direct, step, *, tol=1e-6) -> list[str]:
    """Compare independent (before, after) measurements for each named check.

    The caller supplies *trusted* nominal predictions and separate measurements
    of original solids and reopened STEP. Compare both endpoints, the signed
    delta and consistency across kernels, including dimensions meant to stay
    fixed. Coverage is limited to the named checks.
    """
    if digest(record(before, after | {"history": before["history"]})) != digest(after):
        raise ValueError("inconsistent revision history")
    if not nominal or nominal.keys() != direct.keys() or nominal.keys() != step.keys():
        raise ValueError("missing or extra measurement")
    if type(tol) not in (int, float) or not isfinite(tol) or tol < 0:
        raise ValueError("invalid tolerance")
    changed = []
    for name, expected in nominal.items():
        pairs = (expected, direct[name], step[name])
        for pair in pairs:
            if (
                type(pair) not in (list, tuple)
                or len(pair) != 2
                or any(type(x) not in (int, float) or not isfinite(x) for x in pair)
            ):
                raise ValueError("expected finite pairs")
        lo, hi = zip(*pairs, strict=True)
        for group, limit in ((lo, tol), (hi, tol), ([b - a for a, b in pairs], 2 * tol)):
            if not all(map(isfinite, group)) or max(group) - min(group) > limit:
                raise ValueError(f"{name} measurement mismatch")
        if all(abs(a - b) > 2 * tol + 4 * (ulp(a) + ulp(b)) for a, b in pairs):
            changed.append(name)
    if not changed:
        raise ValueError("no change visible in both previews")
    return changed
