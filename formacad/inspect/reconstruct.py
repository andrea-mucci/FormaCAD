"""Reconstruct, apply one typed change and bind both drafts to all input rays."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from formacad.data import camera
from formacad.data.private_io import private_output, read_unique
from formacad.inspect import source_checks, review_edit
from formacad.kernel import pedestal
from formacad.kernel.axial_program import require, scalar
from formacad.solvers.stock_family import reconstruct, kernel


def preview(obs, request):
    require(
        type(request) is dict
        and set(request) == {"field", "delta_mm"}
        and type(request["field"]) is str
        and scalar(request["delta_mm"], -10000, 10000)
        and request["delta_mm"] != 0,
        "expected a signed change in mm",
    )
    source, scores, measurement = reconstruct(obs)
    field = request["field"]
    if kernel(source) is pedestal:
        require(field in pedestal.DIMS, "unsupported pedestal edit")
        new = source[field] + request["delta_mm"]
        require(new != source[field], "unchanged dimension")
        proposed = pedestal.validate(dict(source, **{field: new}))
        links = []
    else:
        require(
            field in ("height", "width", "length", "diameter", "depth") and field in source,
            "unsupported stock edit",
        )
        old = source[field]
        edit = review_edit.propose(
            source, dict(field=field, from_mm=old, to_mm=old + request["delta_mm"])
        )
        proposed, links = edit["proposed"], edit["linked_fields"]
    return review_edit.bind(
        dict(
            schema="formacad.reconstruction-review.v1",
            stage="after solver",
            camera_sha256=camera.camera_digest(obs),
            view_agreement=scores,
            height_measurement=measurement,
            units="mm",
            source=source,
            request=request,
            proposed=proposed,
            linked_fields=links,
            approved=False,
            review_required=True,
            scope="Fixed midpoint. Hidden cavities and small features can be missed. Independently verify the interior, family, placement and dimensions. No physical accuracy guarantee.",
        )
    )


def _publish(proposal, output, reply):
    if reply is not None:
        review_edit.check_reply(proposal, reply)
    output = Path(output)
    private_output(output)
    with TemporaryDirectory(dir=output) as temp:
        bundle = Path(temp) / "review"
        bundle.mkdir()
        (bundle / "preview.json").write_text(json.dumps(proposal, indent=2, allow_nan=False) + "\n")
        if reply is not None:
            for name in ("source", "proposed"):
                program = proposal[name]
                kernel(program).export(program, bundle / name)
        bundle.rename(output / "review")
    return dict(exported_for_review=reply is not None, approved=False)


def run(observation, request, output, reply=None, height_evidence=None, interior_evidence=None):
    proposal = preview(camera.read_observation(observation), read_unique(request))
    if height_evidence is not None:
        proposal["independent_height"] = source_checks.height(
            Path(height_evidence), proposal["camera_sha256"], proposal["source"]["height"]
        )
    if interior_evidence is not None:
        proposal["independent_interior"] = source_checks.interior(
            Path(interior_evidence), proposal["camera_sha256"], proposal["source"]
        )
    if height_evidence is not None or interior_evidence is not None:
        proposal.pop("preview_sha256")
        proposal = review_edit.bind(proposal)
    answer = None if reply is None else read_unique(reply)
    require(reply is None or type(answer) is dict, "invalid confirmation")
    return _publish(proposal, output, answer)
