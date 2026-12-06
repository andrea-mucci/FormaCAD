"""Recover affine feature tracks from aligned, independently varied design states."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import affine, tools34, unified_geometry as geo
from .placement import dimensions


class Review(ValueError):
    """Insufficient independent evidence for a unique reconstruction."""


def ranker():
    return nn.Sequential(
        nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def observe(request, changes):
    """Measure canonical signed centre coordinates and sizes. Preserve group identity."""
    states = []
    for change in changes:
        p = affine.expand_parameters(request, change)
        fields = {}
        for i, feature in enumerate(request["features"]):
            for axis, span in (("x", "width"), ("y", "depth")):
                ref = feature[axis]
                v = 0 if ref == 0 else p[ref.removeprefix("-")] * (-1 if ref.startswith("-") else 1)
                start, end, _ = geo.ANCHORS[axis]
                anchor = feature[axis + "_from"]
                fields[f"f{i}_{axis}"] = {
                    start: v - p[span] / 2,
                    end: p[span] / 2 - v,
                    "center": v,
                }[anchor]
            for key in feature.keys() - {"kind", "mirror", "parent", "x", "y", "x_from", "y_from"}:
                fields[f"f{i}_{key}"] = p[feature[key]]
        states.append(dict(parameters=request["parameters"] | change, fields=fields))
    groups = [
        {k: f[k] for k in ("kind", "mirror", "parent") if k in f} for f in request["features"]
    ]
    return dict(
        groups=groups,
        states=states,
        **({"finish": request["finish"]} if "finish" in request else {}),
    )


def candidates(data, tol):
    """One omitted observation per candidate fit. Row zero is the trusted original."""
    states = data["states"]
    if not isinstance(states, list) or not states:
        raise Review("Supply a trusted original and independent probes")
    names = sorted(states[0]["parameters"])
    keys = sorted(states[0]["fields"])
    if not names or not 0 < tol <= 0.01 or not len(names) + 4 <= len(states) <= 128 or not keys:
        raise Review("Need independent probes, redundancy and a positive measurement tolerance")
    for s in states:
        dimensions(s["parameters"])
        dimensions(s["fields"])
        if sorted(s["parameters"]) != names or sorted(s["fields"]) != keys:
            raise Review("Inconsistent measurement columns")
    x, y = (
        np.array([[s[k][a] for a in cols] for s in states], float)
        for k, cols in (("parameters", names), ("fields", keys))
    )
    dx, dy = x[1:] - x[0], y[1:] - y[0]
    n = len(dx)
    mask = ~np.eye(n, dtype=bool)
    a = np.stack([dx[m] for m in mask])
    cond = np.linalg.cond(a)
    if not np.isfinite(cond).all() or cond.max() > 1e5:
        raise Review("Vary the drivers independently and repeat observations")
    # [field, omitted probe, driver]. All fits pass through the trusted original.
    weights = (np.linalg.pinv(a) @ np.stack([dy[m] for m in mask])).transpose(2, 0, 1)
    residual = np.abs(weights @ dx.T - dy.T[:, None, :])
    kept = np.sort(residual[:, mask].reshape(len(keys), n, n - 1), axis=-1)
    held = np.diagonal(residual, axis1=1, axis2=2)
    scale = np.maximum(1e-7, np.max(np.abs(dy), axis=0))[:, None]
    stats = np.stack(
        [
            np.log1p(v / scale)
            for v in (kept[:, :, -1], kept.mean(-1), held, np.median(kept, axis=-1))
        ]
        + [np.log1p(np.abs(weights).sum(-1)), np.broadcast_to(np.log1p(cond), held.shape)],
        axis=-1,
    )
    return names, keys, x, y, weights, kept[:, :, -1], stats


def recover(data, model=None, *, tol=1e-7, fallback=True):
    if set(data) - {"groups", "states", "finish"}:
        raise Review("Unexpected observation metadata")
    names, keys, x, y, w, errors, stats = candidates(data, tol)
    if model is None:
        chosen = errors.argmin(1)
    else:
        with torch.no_grad():
            chosen = model(torch.tensor(stats, dtype=torch.float32)).squeeze(-1).argmax(1).numpy()
    out = dict(parameters=dict(data["states"][0]["parameters"]), features=[], relations={})
    if "finish" in data:
        out["finish"] = deepcopy(data["finish"])
    refs = {}
    repairs = 0
    omitted = {}
    for j, key in enumerate(keys):
        good = np.flatnonzero(errors[j] <= tol)
        if not len(good):
            raise Review("No consistent affine fit for " + key)
        # Even valid fits may disagree outside the observed range. Never break a tie by score.
        if np.ptp(w[j, good], axis=0).max() > 1e-8:
            raise Review("Ambiguous driver response for " + key)
        i = int(chosen[j])
        if i not in good:
            if not fallback:
                raise Review("Selected repair failed replay")
            repairs += 1
            i = int(errors[j].argmin())
        slopes = np.round(w[j, i], 12)
        delta = np.abs((x - x[0]) @ slopes + y[0, j] - y[:, j])
        bad = np.flatnonzero(delta > tol)
        if len(bad):
            if list(bad) != [i + 1]:
                raise Review("Rounded reconstruction failed replay")
            omitted[key] = i + 1
        offset = round(float(y[0, j] - x[0] @ slopes), 10)
        terms = [dict(source=k, scale=float(v)) for k, v in zip(names, slopes, strict=True) if v]
        if len(terms) == 1 and terms[0]["scale"] == 1 and offset == 0:
            refs[key] = terms[0]["source"]
        elif not terms and offset == 0 and key.endswith(("_x", "_y")):
            refs[key] = 0
        else:
            if key in names:
                raise Review("Reserved field name collides with a driver")
            refs[key] = key
            if terms:
                out["relations"][key] = dict(
                    offset=offset, **(terms[0] if len(terms) == 1 else dict(terms=terms))
                )
            else:
                out["parameters"][key] = offset
    for i, group in enumerate(data["groups"]):
        if not group.keys() <= {"kind", "mirror", "parent"}:
            raise Review("Unexpected group metadata")
        prefix = f"f{i}_"
        fields = {k[len(prefix) :]: refs.pop(k) for k in keys if k.startswith(prefix)}
        out["features"].append(dict(group, x_from="center", y_from="center", **fields))
    if refs:
        raise Review("Unassigned measurements")
    geo.compile_graph(out)
    # Replay the actual lowered bindings, including constant and offset rounding.
    rebuilt = observe(out, [s["parameters"] for s in data["states"]])
    for i, (actual, expected) in enumerate(zip(rebuilt["states"], data["states"], strict=True)):
        for key, v in expected["fields"].items():
            if omitted.get(key) != i and abs(actual["fields"][key] - v) > tol:
                raise Review("Final replay failed")
    return out, dict(fallback_fields=repairs, excluded_observations=omitted)


def edit(request, changes, locked=()):
    """Immutable edit. Locks address root/derived names or measured fields via @f0_x."""
    before = affine.expand_parameters(request)
    after = affine.expand_parameters(request, changes)
    for state, p in zip(observe(request, [{}, changes])["states"], (before, after), strict=True):
        p.update({"@" + k: v for k, v in state["fields"].items()})
    if not isinstance(locked, (list, tuple, set)) or any(
        not isinstance(k, str) or k not in before or abs(before[k] - after[k]) > 1e-9
        for k in locked
    ):
        raise Review("Unknown or changed lock")
    result = deepcopy(request)
    result.pop("edits", None)
    result["parameters"].update(changes)
    geo.compile_graph(result)
    return result


def load(path):
    model = ranker()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    request, report = recover(
        json.loads(args.observations.read_text()), load(args.model) if args.model else None
    )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    tools34.save(args.output / "review.json", report)
    tools34.save(args.output / "request.json", request)


if __name__ == "__main__":
    main()
