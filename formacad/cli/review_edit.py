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


def run(source, request, output, reply=None, observation=None, *, legacy=False):
    program, change = read(source), read(request)
    if observation is None:
        proposal = propose(program, change)
    else:
        from formacad.cli.measured_draft import read_observation

        proposal = spatial_proposal(program, change, read_observation(observation), legacy=legacy)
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
    parser.add_argument("--reply", type=Path)
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit(
            "No reviewed bundle published. Check program, target, linked cuts, camera agreement, cut dimensions, confirmation and fresh private output."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
