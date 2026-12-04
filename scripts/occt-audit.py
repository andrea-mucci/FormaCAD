"""Read STEP solids directly through OCP. Demo folders must include a successful result.json."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import OCP
from OCP import TopAbs
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape

TOLERANCE = 1e-6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect_step(path, expected=None):
    require(path.suffix.lower() in (".step", ".stp"), "expected STEP input")
    sha = digest(path)
    reader = STEPControl_Reader()
    require(reader.ReadFile(str(path)) == IFSelect_RetDone, "STEP read failed")
    reader.SetSystemLengthUnit(1.0)
    roots = reader.NbRootsForTransfer()
    transferred = reader.TransferRoots()
    require(
        roots == transferred == reader.NbShapes() == 1, "expected a single transferred STEP root"
    )
    shape = reader.OneShape()
    require(
        not shape.IsNull() and shape.ShapeType() == TopAbs.TopAbs_SOLID,
        "expected one solid, without compound or stray geometry",
    )
    require(BRepCheck_Analyzer(shape, True).IsValid(), "BRepCheck failed")
    counts = {}
    for kind in ("SOLID", "SHELL", "FACE", "WIRE", "EDGE", "VERTEX"):
        items = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, getattr(TopAbs, "TopAbs_" + kind), items)
        counts[kind.lower()] = items.Extent()
    require(
        counts["solid"] == 1 and counts["shell"] >= 1 and counts["face"] >= 1,
        "empty or multiple solids",
    )
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, 1e-9, True, False)
    volume = props.Mass()
    require(math.isfinite(volume) and volume > 0, "expected finite positive closed volume")
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    require(not box.IsVoid() and not box.IsOpen(), "empty or open bounds")
    bounds = box.Get()
    require(
        all(map(math.isfinite, bounds))
        and all(a < b for a, b in zip(bounds[:3], bounds[3:], strict=True)),
        "invalid extents",
    )
    record = dict(
        path=str(path),
        roots=roots,
        transferred=transferred,
        brep_valid=True,
        topology=counts,
        bounds_mm=bounds,
        volume_mm3=volume,
        sha256=sha,
        compared_to_manifest=expected is not None,
    )
    if expected is not None:
        require(sha == expected["sha256"], f"{path.name} hash mismatch")
        target = expected["volume_mm3"]
        require(
            type(target) in (int, float)
            and math.isfinite(target)
            and target > 0
            and math.isclose(volume, target, rel_tol=TOLERANCE),
            f"{path.name} volume mismatch",
        )
        record.update(expected_volume_mm3=target, relative_error=abs(volume - target) / target)
    return record


def inspect_input(path):
    if not path.is_dir():
        return dict(records=[inspect_step(path)])
    manifest = path / "result.json"
    result = json.loads(manifest.read_text())
    require(
        result["ok"] is True and isinstance(result["checks"], list) and result["checks"],
        "expected a successful nonempty manifest",
    )
    names = [probe["step"] for probe in result["checks"]]
    present = {
        f.name for f in path.iterdir() if f.is_file() and f.suffix.lower() in (".step", ".stp")
    }
    require(
        len(set(names)) == len(names) and set(names) == present,
        "missing, unlisted or repeated STEP files",
    )
    identities = {}
    for name, key in [("part.FCStd", "native_sha256"), ("part.py", "program_sha256")]:
        identities[name] = digest(path / name)
        require(identities[name] == result[key], f"{name} hash mismatch")
    records = [inspect_step(path / probe["step"], probe) for probe in result["checks"]]
    return dict(manifest_sha256=digest(manifest), artifact_hashes=identities, records=records)


def audit(paths):
    inputs = []
    for path in paths:
        try:
            inputs.append(dict(path=str(path), ok=True, **inspect_input(path)))
        except Exception as exc:
            inputs.append(dict(path=str(path), ok=False, error=f"{type(exc).__name__}: {exc}"))
    return dict(
        ok=bool(inputs) and all(i["ok"] for i in inputs),
        ocp=OCP.__version__,
        relative_volume_tolerance=TOLERANCE,
        verified_files=sum(len(i.get("records", [])) for i in inputs),
        inputs=inputs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--output", type=Path, help="write a fresh JSON report")
    args = p.parse_args()
    result = audit(args.paths)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(text)
        print(f"{result['verified_files']} verified STEP files. See {args.output}")
    else:
        print(text, end="")
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
