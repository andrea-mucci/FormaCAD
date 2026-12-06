"""Suggest a reviewed change within explicit allowances on an editable plate request."""

import argparse
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from .affine import expand_parameters
from .design import build, compare_shapes
from .hybrid_native import require
from .placement import dimensions
from .unified_geometry import compile_graph, oracle

LIMIT = 256


def _values(key, spec):
    if isinstance(spec, dict):
        require(set(spec) == {"min", "max", "step"}, "Use min, max and step for a grid.")
        for value in spec.values():
            dimensions({key: value})
        lo, hi, step = (Fraction(str(spec[k])) for k in ("min", "max", "step"))
        require(lo <= hi and step > 0, "Use ordered bounds and a positive step.")
        count = int((hi - lo) / step) + 1
        require(count <= LIMIT, "Too many grid points.")
        return [float(lo + i * step) for i in range(count)]
    require(isinstance(spec, list) and 0 < len(spec) <= LIMIT, "Supply values or a grid.")
    for value in spec:
        dimensions({key: value})
    return spec


def candidates(parameters, allowed):
    """Original values remain options. Prefer fewer changed drivers, then less motion."""
    dimensions(parameters)
    require(
        isinstance(allowed, dict) and allowed.keys() <= parameters.keys(),
        "Only independent drivers can be relaxed.",
    )
    axes = {}
    count = 1
    for k in sorted(allowed):
        axes[k] = sorted({parameters[k], *_values(k, allowed[k])})
        count *= len(axes[k])
        require(
            count <= LIMIT, f"Limit the Cartesian grid to {LIMIT} states including the original."
        )

    def rank(change):
        # Normalize mixed angular/linear edits by each driver's allowed excursion.
        distance = sum(
            abs(v - parameters[k]) / max(abs(a - parameters[k]) for a in axes[k])
            for k, v in change.items()
        )
        return len(change), distance, tuple(change.items())

    return sorted(
        (
            {k: v for k, v in zip(axes, values, strict=True) if v != parameters[k]}
            for values in product(*axes.values())
        ),
        key=rank,
    )


def verify(request):
    """Filter with analytic guards, then check the nominal solid and every supplied edit."""
    stage = "constraints"
    checked = []
    edit = None
    try:
        graph = compile_graph(request)
        for edit in [{}, *request.get("edits", [])]:
            stage = "reference"
            reference = oracle(request, edit)
            stage = "rebuild"
            actual = build(graph, edit or None)[0]
            require(actual.isValid() and len(actual.Solids()) == 1, "Expected one valid solid.")
            stage = "comparison"
            match = compare_shapes(reference, actual)
            require(
                match["ok"], "Compiled and reference solids disagree or comparison inconclusive."
            )
            checked.append(
                dict(
                    edit=edit,
                    volume_mm3=round(actual.Volume(), 6),
                    relative_difference=round(match["relative_difference"], 10),
                )
            )
    except (ImportError, MemoryError):
        raise
    except Exception as exc:
        # OCCT exposes several native exception types. Never accept a failed comparison.
        return dict(
            ok=False,
            stage=stage,
            edit=edit,
            reason=str(exc)[:240] or type(exc).__name__,
            checked=checked,
        )
    return dict(ok=True, checked=checked)


def _changes(original, proposed, edit):
    before = expand_parameters(original, edit or None)
    after = expand_parameters(proposed, edit or None)
    return {
        k: dict(before=v, after=after[k], derived=k not in original["parameters"])
        for k, v in sorted(before.items())
        if v != after[k]
    }


def suggest(request, allowed):
    """Search only the explicitly editable grid. Never alter the input or auto-export."""
    require(
        isinstance(request, dict) and "parameters" in request, "Supply a unified plate request."
    )
    grid = candidates(request["parameters"], allowed)
    # A complete before/after report requires meaningful original driver values.
    expand_parameters(request)
    for edit in request.get("edits", []):
        expand_parameters(request, edit)
    attempts = []
    report = dict(
        status="unresolved",
        review_required=True,
        original=deepcopy(request),
        allowed=deepcopy(allowed),
        grid_size=len(grid),
        attempts=attempts,
    )
    for delta in grid:
        trial = deepcopy(request)
        trial["parameters"].update(delta)
        check = verify(trial)
        attempts.append(dict(delta=delta, **check))
        if not check["ok"]:
            continue
        if not delta:
            return report | dict(status="valid")
        changes = [
            dict(edit=edit, parameters=_changes(request, trial, edit))
            for edit in [{}, *trial.get("edits", [])]
        ]
        return report | dict(status="suggested", suggestion=trial, delta=delta, changes=changes)
    return report


def suggest_stress(proposal, allowed):
    """Inspect a hypothetical feedback edit separately from the user's design."""
    require(
        isinstance(proposal, dict) and not proposal.get("clarification"),
        "Choose a single interpretation before testing a stress edit.",
    )
    request = deepcopy(proposal["request"])
    edit = proposal["feedback"]["tested"]
    dimensions(edit)
    require(bool(edit) and edit.keys() <= request["parameters"].keys(), "Invalid stress edit.")
    request["parameters"].update(edit)
    return suggest(request, allowed) | dict(
        hypothetical=True, stress_edit=deepcopy(edit), source_request=deepcopy(proposal["request"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "request", type=Path, help="Unified request JSON with parameters and features"
    )
    parser.add_argument(
        "--allow", required=True, help="JSON mapping drivers to lists or min/max/step"
    )
    parser.add_argument("--output", required=True, type=Path, help="Fresh review directory")
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Read a proposal and start from its hypothetical feedback edit",
    )
    args = parser.parse_args()
    try:
        run = suggest_stress if args.stress else suggest
        result = run(json.loads(args.request.read_text()), json.loads(args.allow))
        files = {"report.json": result}
        if "suggestion" in result:
            files["suggestion.json"] = result["suggestion"]
        encoded = {
            name: json.dumps(obj, indent=2, allow_nan=False) + "\n" for name, obj in files.items()
        }
        args.output.mkdir(parents=True, exist_ok=False)
        for name, content in encoded.items():
            (args.output / name).write_text(content)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{result['status']}. Review {args.output / 'report.json'}. No edit applied.")


if __name__ == "__main__":
    main()
