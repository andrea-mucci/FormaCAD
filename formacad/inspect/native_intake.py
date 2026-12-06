"""Count static FreeCAD evidence or check one local pad packet for human review."""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from cadbench import native18 as native_reader
from cadbench import native18_pad as local_pad
from formacad.data.private_io import private_output, read_unique
from formacad.eval import real


def require(condition):
    if not condition:
        raise ValueError("native review evidence missing or inconsistent")


def census(roots):
    """Count byte-distinct documents, including static failures. Never follow directory links."""
    seen = set()
    counts = dict(
        files=0,
        unreadable=0,
        duplicates=0,
        static_failures=0,
        parsed=0,
        with_sketch=0,
        with_pad=0,
        with_constraints=0,
        with_expressions=0,
        adjacent_review_packet=0,
    )
    for root in roots:
        require(root.is_dir() and not root.is_symlink())
        for directory, _, files in root.walk(on_error=raise_scan_error):
            for name in files:
                path = directory / name
                if path.suffix.casefold() != ".fcstd" or path.is_symlink():
                    continue
                counts["files"] += 1
                counts["adjacent_review_packet"] += (directory / "native-review.json").is_file()
                try:
                    require(path.is_file())
                    digest = real.file_hash(path)
                except (ValueError, OSError):
                    counts["unreadable"] += 1
                    continue
                if digest in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(digest)
                try:
                    graph = native_reader.inspect(path)
                    require(graph["source_sha256"] == digest)
                    summary = graph["summary"]
                except Exception:
                    counts["static_failures"] += 1
                    continue
                counts["parsed"] += 1
                counts["with_sketch"] += "Sketcher::SketchObject" in summary["types"]
                counts["with_pad"] += "PartDesign::Pad" in summary["types"]
                counts["with_constraints"] += bool(summary["constraints"])
                counts["with_expressions"] += bool(summary["expressions"])
    return dict(counts, distinct_bytes=len(seen), promoted=0)


def raise_scan_error(error):
    raise error


FILES = ("source.FCStd", "rights.txt", "metrology.txt", "capture.json")
IDENTITY = ("creator_id", "creator_credit", "project_id", "family_id", "source", "asset_id")
REVIEW = (
    "acquisition_allowed",
    "local_training_allowed",
    "original_work",
    "independent_measurement",
    "physical_capture",
    "calibration_reviewed",
)


def valid_text(value):
    return isinstance(value, str) and bool(real.normalized(value))


def vector(value):
    require(isinstance(value, list) and len(value) == 3)
    require(all(type(x) in (int, float) and math.isfinite(x) and abs(x) <= 100000 for x in value))
    return value


def private_file(root, name):
    path = root / name
    require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 32 * 1024**2)
    return path


def evidence(root):
    packet = read_unique(private_file(root, "native-review.json"))
    require(
        set(packet)
        == {
            "schema",
            "identity",
            "feature",
            "sha256",
            "review",
            "reviewer",
            "license",
            "intended_use",
            "frame",
            "measured_mm",
            "uncertainty_mm",
            "tolerance_mm",
        }
    )
    require(packet["schema"] == "formacad.private.native-review.v1")
    require(packet["intended_use"] == "local_training_candidate")
    require(packet["frame"] == "local_sketch_mm")
    require(all(valid_text(packet[k]) for k in ("feature", "reviewer", "license")))
    require(set(packet["identity"]) == set(IDENTITY))
    require(all(valid_text(x) for x in packet["identity"].values()))
    require(
        set(packet["review"]) == set(REVIEW) and all(v is True for v in packet["review"].values())
    )
    hashes = {name: real.file_hash(private_file(root, name)) for name in FILES}
    require(hashes == packet["sha256"] and len(set(hashes.values())) == len(FILES))
    for name in ("rights.txt", "metrology.txt"):
        require(valid_text((root / name).read_text(encoding="utf-8")))
    tolerance = packet["tolerance_mm"]
    require(type(tolerance) in (int, float) and 0 < tolerance <= 0.5)
    require(all(x > 0 for x in vector(packet["measured_mm"])))
    require(all(0 < x < tolerance for x in vector(packet["uncertainty_mm"])))
    return packet


def check_separation(packet, index_list, standing):
    """Deliberately admit only previously unseen contributors and projects to review."""
    real.frozen(standing)
    rows, sources = real.inventory(index_list)
    require(sources == read_unique(standing / "panel.json")["sources"])
    claimed = {real.normalized(v) for v in packet["identity"].values()} | set(
        packet["sha256"].values()
    )
    for row in rows:
        recorded = real.identity(row)
        require(len(recorded) == 8 and all(value for _, value in recorded))
        require(claimed.isdisjoint(value for _, value in recorded))
    return len(rows)


def bounds(directory):
    import cadquery

    shape = cadquery.importers.importStep(str(directory / "local.step")).val()
    box = shape.BoundingBox()
    return [box.xmin, box.ymin, box.zmin], [box.xmax, box.ymax, box.zmax]


def review(root, index_list, standing, output):
    import numpy as np

    require(not root.is_symlink())
    packet = evidence(root)
    checked = check_separation(packet, index_list, standing)
    points = read_unique(root / "capture.json")
    require(isinstance(points, list) and 32 <= len(points) <= 250000)
    cloud = np.asarray([vector(point) for point in points], dtype=float)
    require(len(np.unique(cloud, axis=0)) >= 32)
    graph = native_reader.inspect(root / "source.FCStd")
    require(graph["source_sha256"] == packet["sha256"]["source.FCStd"])
    require(not graph["baseline"]["unresolved"])
    require(not graph["summary"]["mismatched_cache"] and not graph["summary"]["unresolved_links"])
    recipe = local_pad.recipe(graph, packet["feature"])
    private_output(output)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        local_pad.rebuild(recipe, stage / "original")
        local_pad.rebuild(dict(recipe, length_mm=1.1 * recipe["length_mm"]), stage / "edited")
        low, high = np.asarray(bounds(stage / "original"))
        spans = high - low
        edit_low, edit_high = np.asarray(bounds(stage / "edited"))
        require(np.allclose(edit_high - edit_low, spans * [1, 1, 1.1], atol=1e-6, rtol=1e-7))
        error = np.abs(spans - packet["measured_mm"])
        tolerance = packet["tolerance_mm"]
        require(np.all(error + packet["uncertainty_mm"] <= tolerance))
        capture_error = np.abs(np.stack([cloud.min(axis=0) - low, cloud.max(axis=0) - high]))
        require(np.all(capture_error <= tolerance))
        require(evidence(root) == packet)
        summary = dict(
            status="manual_review_only",
            promoted=0,
            inventory_checked=checked,
            scale_verified=False,
            full_design_verified=False,
            restricted_to_local_use=True,
        )
        real.write(
            stage / "review.json",
            dict(
                summary=summary,
                packet=packet,
                supplied_span_error_mm=error.tolist(),
                capture_extrema_error_mm=capture_error.tolist(),
                standing_digest=real.file_hash(standing / "panel.json"),
            ),
        )
        stage.rename(output / "pending")
    return summary


def main(argv=None):
    parser = real.Parser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    scan = commands.add_parser("census")
    scan.add_argument("roots", nargs="+", type=Path)
    check = commands.add_parser("review")
    for name in ("root", "index-list", "standing", "output"):
        check.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        with real.quiet():
            if args.action == "census":
                result = census(args.roots)
            else:
                result = review(args.root, args.index_list, args.standing, args.output)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except Exception:
        parser.exit(1, "Native evidence check refused. Inspect inputs privately. No release.\n")


if __name__ == "__main__":
    main()
