"""Preview one explicit dimension change and bind a reviewed export to that preview."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from formacad.kernel import axial_program, compound_stock
from formacad.kernel.axial_program import require, scalar
from formacad.data.private_io import private_output, read_unique as read


def adapter(program):
    require(type(program) is dict, "expected a program")
    kernel = compound_stock if "schema" in program else axial_program
    kernel.validate(program)
    return kernel


def propose(program, request):
    """Numeric edits only. Never break a dimension link or silently change cut type."""
    kernel = adapter(program)
    require(type(request) is dict and set(request) == {"field", "from_mm", "to_mm"}, "bad edit")
    field = request["field"]
    old, new = request["from_mm"], request["to_mm"]
    require(
        type(field) is str and scalar(old, 0, 10000) and scalar(new, 0, 10000) and old != new,
        "expected a numeric change",
    )
    parts = field.split(".")
    links = []
    count = 1
    if len(parts) == 1:
        allowed = {"width", "length", "height"}
        if kernel is axial_program:
            allowed.add("diameter")
            if not program["through"]:
                allowed.add("depth")
            elif field == "height":
                links.append("depth")
        elif field == "height":
            links.extend(
                f"groups.{name}.depth"
                for name, group in sorted(program["groups"].items())
                if group["depth"] == "through"
            )
        if program["solid"] == "cylinder":
            allowed.remove("length")
            if field == "width":
                links.append("length")
        require(field in allowed and program[field] == old, "unsupported or stale dimension")
        updated = kernel.edit(program, **{field: new})
    else:
        require(
            kernel is compound_stock
            and parts[0] == "groups"
            and len(parts) in (3, 4)
            and parts[1] in program["groups"]
            and parts[-1] in ("diameter", "depth"),
            "unsupported cut edit",
        )
        group = program["groups"][parts[1]]
        count = len(group["offsets"])
        key = parts[-1]
        if len(parts) == 4:
            step = group["counterbore"]
            require(
                parts[2] == "counterbore" and step is not None and step[key] == old,
                "unsupported or stale shoulder",
            )
            patch = {"counterbore": {**step, key: new}}
        else:
            require(group[key] == old, "linked or stale cut dimension")
            patch = {key: new}
        updated = kernel.edit(program, groups={parts[1]: patch})
    preview = dict(
        schema="formacad.review-edit.v1",
        units="mm",
        review_required=True,
        approved=False,
        source=program,
        request=request,
        proposed=updated,
        linked_fields=links,
        targeted_group_cuts=count if len(parts) > 1 else None,
        placement="Stock midpoint stays fixed. Cut depths are measured from the top.",
    )
    return bind(preview)


def bind(preview):
    encoded = json.dumps(preview, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(preview, preview_sha256=hashlib.sha256(encoded).hexdigest())


def check_reply(preview, reply):
    require(
        type(reply) is dict
        and set(reply) == {"preview_sha256", "export_for_review"}
        and reply["export_for_review"] is True
        and reply["preview_sha256"] == preview["preview_sha256"],
        "review the current proposal first",
    )


def spatial_proposal(program, request, obs, *, legacy=False):
    from formacad.inspect.spatial_target import resolve

    change, evidence = resolve(program, request, obs, legacy=legacy)
    preview = propose(program, change)
    del preview["preview_sha256"]
    schema = "formacad.spatial-review.v1" if legacy else "formacad.spatial-review.v2"
    return bind(dict(preview, schema=schema, spatial=evidence))


def measured_proposal(preview, packet, tolerance_mm):
    from formacad.inspect.edit_measurements import check

    require(preview["schema"] == "formacad.spatial-review.v2", "current spatial review required")
    evidence = check(preview["source"], preview["spatial"]["camera_sha256"], packet, tolerance_mm)
    updated = dict(preview, schema="formacad.measured-spatial-review.v1", supplied=evidence)
    del updated["preview_sha256"]
    return bind(updated)


def run(
    source,
    request,
    output,
    reply=None,
    observation=None,
    *,
    legacy=False,
    measurements=None,
    record=None,
    source_tolerance_mm=None,
    initial=None,
    fixture=None,
    repeat_side=None,
):
    program, change = read(source), read(request)
    if observation is None:
        proposal = propose(program, change)
    else:
        from formacad.cli.measured_draft import read_observation

        camera = read_observation(observation)
        proposal = spatial_proposal(program, change, camera, legacy=legacy)
    options = (measurements, record, source_tolerance_mm)
    if any(item is not None for item in options):
        require(all(item is not None for item in options), "supply all measurement options")
        packet = read(measurements)
        with Path(record).open("rb") as stream:
            require(stream.read(1), "empty measurement record")
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(packet.get("record_sha256") == digest, "measurement record changed")
        proposal = measured_proposal(proposal, packet, source_tolerance_mm)
    if any(item is not None for item in (initial, fixture, repeat_side)):
        from formacad.inspect.fiducials import screen

        require(
            observation is not None
            and initial is not None
            and fixture is not None
            and repeat_side in ("positive", "negative")
            and not legacy,
            "supply the initial capture, fixture and repeated side",
        )
        readings = read(fixture)
        action = 1 if repeat_side == "positive" else 2
        result = screen(read_observation(initial), camera, action, readings)
        require(result["decision"] == "review", "unverified replacement")
        del proposal["preview_sha256"]
        proposal = bind(
            dict(proposal, replacement=dict(side=repeat_side, fixture=readings, screen=result))
        )
    if reply is not None:
        check_reply(proposal, read(reply))
    output = Path(output)
    private_output(output)
    # Publish a complete bundle only after STEP reopens and matches the requested program.
    with TemporaryDirectory(dir=output) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        if reply is not None:
            adapter(proposal["proposed"]).export(proposal["proposed"], bundle / "draft")
        (bundle / "preview.json").write_text(json.dumps(proposal, indent=2, allow_nan=False) + "\n")
        bundle.rename(output / "review")
    return dict(exported_for_review=reply is not None, approved=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "request", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--observation", type=Path, help="Six registered views for a world XY request"
    )
    parser.add_argument("--initial", type=Path, help="Original six views before a replacement")
    parser.add_argument("--fixture", type=Path, help="Survey and marker readings for both captures")
    parser.add_argument("--repeat-side", choices=("positive", "negative"), help="Repeated Z view")
    parser.add_argument("--record", type=Path, help="Original private instrument record")
    parser.add_argument("--measurements", type=Path, help="Independent compound source readings")
    parser.add_argument(
        "--source-tolerance-mm",
        type=float,
        help="Maximum absolute discrepancy including supplied bounds for every source field",
    )
    parser.add_argument("--reply", type=Path)
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit(
            "No reviewed bundle published. Check program, target, linked cuts, camera agreement, cut dimensions, independent evidence, confirmation and fresh private output."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
