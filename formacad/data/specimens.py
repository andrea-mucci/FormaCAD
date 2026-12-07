"""Private, evaluation-only physical panels with pre-enrolled attempts."""

from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np

from formacad.data import camera
from formacad.data.private_io import private_output, read_unique

CONDITIONS = ("initial", "repeat", "partial", "motion", "bias", "pose")
INTERIORS = ("solid", "blind", "through", "sealed")
IDENTITY = ("creator", "project", "specimen", "family")
ATTEST = (
    "local_evaluation_permitted",
    "same_physical_specimen",
    "independent_reference_blind_to_predictions",
    "calibration_and_records_checked_where_available",
    "all_attempts_recorded",
)
GUIDE = """Physical height and interior study. Local evaluation only.

Read PHYSICAL54.md in the project before collecting anything.
Fill roster.json with private stable codes. Check aliases, consent, and independence.
Run the register command BEFORE collection. Preserve a separate dated copy of
registration.json. It fixes the roster and opens numbered specimen folders.
Collect six physical conditions per specimen and record every failure.
Use independent blinded height and interior checks. Keep original logs locally.
Complete each record.json and its supporting files as described in PHYSICAL54.md.
Run seal once, then check. Archive dated copies privately. No automatic release.
"""


def require(ok):
    if not ok:
        raise ValueError("invalid private physical panel")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def write(path, value):
    with path.open("x") as stream:
        path.chmod(0o600)
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def private(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink())
    require(not any((p / ".git").exists() for p in (root.resolve(), *root.resolve().parents)))
    return root


def file(root, name, limit=2**20):
    path = root / name
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit)
    return path


def read(root, name):
    return read_unique(file(root, name))


def text(value):
    require(type(value) is str and 0 < len(value.strip()) <= 500)
    return value


def code(value):
    key = unicodedata.normalize("NFKC", text(value)).casefold()
    key = "".join(c for c in key if c.isalnum())
    require(key and key not in ("unknown", "none", "tbd"))
    return key


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and 0 < value <= 100000)
    return float(value)


def prepare(root, count=12, *, confirmation=False):
    require(type(count) is int and 1 <= count <= 10000)
    root = Path(root)
    private_output(root)
    (root / "START.txt").write_text(GUIDE)
    write(
        root / "roster.json",
        dict(
            schema="formacad.private.specimen.v1",
            split="confirmation" if confirmation else "pilot",
            independent_new_groups_checked=False,
            enrolled=[dict.fromkeys(IDENTITY, "") for _ in range(count)],
        ),
    )


def template():
    return dict(
        reviewer="",
        checked=dict.fromkeys(ATTEST, False),
        scanner="",
        height=dict(instrument="", readings_mm=[None, None], bound_mm=None),
        interior=dict(instrument="", method="", observed=""),
        captures={key: dict(protocol_log="") for key in CONDITIONS},
    )


def unique(seen, key):
    require(key not in seen)
    seen.add(key)


def roster(root, seen):
    doc = read(root, "roster.json")
    require(set(doc) == {"schema", "split", "independent_new_groups_checked", "enrolled"})
    require(doc["schema"] == "formacad.private.specimen.v1")
    require(doc["split"] in ("pilot", "confirmation"))
    require(doc["independent_new_groups_checked"] is True)
    require(type(doc["enrolled"]) is list and 1 <= len(doc["enrolled"]) <= 10000)
    rows = []
    for item in doc["enrolled"]:
        require(set(item) == set(IDENTITY))
        row = {k: code(item[k]) for k in IDENTITY}
        for key in ("creator", "project", "specimen"):
            unique(seen, (key, row[key]))
        rows.append(row)
    return doc, rows


def binding(root, prior, plan, seen):
    if prior is None:
        require(plan is None)
        pilot = policy = None
    else:
        require(plan is not None)
        prior = private(prior)
        _panel(prior, None, None, seen)
        pilot = digest(file(prior, "seal.json").read_bytes())
        evidence = file(private(plan), "evidence.json", 128 * 1024**2)
        policy = digest(evidence.read_bytes())
        count = read_unique(evidence)["required"]
        require(type(count) is int)
    doc, rows = roster(root, seen)
    require(doc["split"] == ("pilot" if prior is None else "confirmation"))
    if prior is not None:
        require(len(rows) == count)
    return dict(roster=doc, pilot_sha256=pilot, plan_sha256=policy), rows


def register(root, *, prior=None, plan=None):
    root = private(root)
    registration, rows = binding(root, prior, plan, set())
    require(set(p.name for p in root.iterdir()) == {"START.txt", "roster.json"})
    write(root / "registration.json", registration)
    for index in range(len(rows)):
        folder = root / str(index + 1)
        folder.mkdir(mode=0o700)
        write(folder / "record.json", template())
    return len(rows)


def failed(entry):
    if type(entry) is dict and set(entry) == {"failed"}:
        text(entry["failed"])
        return True
    return False


def height(entry):
    if failed(entry):
        return None, None
    require(set(entry) == {"instrument", "readings_mm", "bound_mm"})
    readings = entry["readings_mm"]
    require(type(readings) is list and len(readings) == 2)
    first, second = (Decimal(str(positive(x))) for x in readings)
    bound = Decimal(str(positive(entry["bound_mm"])))
    require(abs(first - second) <= 2 * bound)
    midpoint = (first + second) / 2
    conservative = bound + abs(first - second) / 2
    require(midpoint > conservative)
    return float(midpoint), float(conservative)


def interior(entry):
    if failed(entry):
        return None
    require(set(entry) == {"instrument", "method", "observed"})
    require(entry["method"] in ("ct", "serial_section"))
    require(entry["observed"] in INTERIORS)
    return entry["observed"]


def specimen(folder, seen):
    private(folder)
    record = read(folder, "record.json")
    require(set(record) == set(template()))
    text(record["reviewer"])
    require(canonical(record["checked"]) == canonical(dict.fromkeys(ATTEST, True)))
    instruments = {code(record["scanner"])}
    value, uncertainty = height(record["height"])
    kind = interior(record["interior"])
    hashes = {"record.json": digest(file(folder, "record.json").read_bytes())}
    # Logs are opaque local documents. A reviewer checks their substance.
    for key in ("acquisition", "height", "interior"):
        if key != "acquisition":
            if failed(record[key]):
                continue
            unique(instruments, code(record[key]["instrument"]))
        name = key + ".log"
        data = file(folder, name, 8 * 1024**2).read_bytes()
        require(data.strip())
        hashes[name] = digest(data)
        unique(seen, ("log", digest(data.strip())))
    require(set(record["captures"]) == set(CONDITIONS))
    captures = {}
    for key in CONDITIONS:
        entry = record["captures"][key]
        if failed(entry):
            captures[key] = None
            continue
        require(set(entry) == {"protocol_log"})
        text(entry["protocol_log"])
        name = key + ".npz"
        path = file(folder, name, 2 * 1024**2)
        hashes[name] = digest(path.read_bytes())
        obs = camera.read_observation(path)
        require(set(obs) == set(camera.CAMERA_FIELDS))
        # Ignore packaging, origin, scalar dtype and signed zero when screening copies.
        rays = hashlib.sha256()
        for field in ("mask", "negative_mask", "depth_mm", "negative_depth_mm"):
            rays.update((np.asarray(obs[field], dtype="<f8") + 0.0).tobytes())
        unique(seen, ("rays", rays.hexdigest()))
        require(digest(path.read_bytes()) == hashes[name])
        captures[key] = obs
    require(set(p.name for p in folder.iterdir()) == set(hashes))
    return dict(
        height_mm=value, uncertainty_mm=uncertainty, interior=kind, captures=captures
    ), hashes


def _panel(root, prior, plan, seen, *, seal=False):
    registration, rows = binding(root, prior, plan, seen)
    require(canonical(read(root, "registration.json")) == canonical(registration))
    registered = digest(file(root, "registration.json").read_bytes())
    split = registration["roster"]["split"]
    expected = {
        "START.txt",
        "roster.json",
        "registration.json",
        *(str(i + 1) for i in range(len(rows))),
    }
    require(set(p.name for p in root.iterdir()) == (expected if seal else expected | {"seal.json"}))
    for index, row in enumerate(rows):
        values, hashes = specimen(root / str(index + 1), seen)
        evidence = digest(canonical([registered, index, hashes]))
        row.update(split=split, evidence_sha256=evidence, **values)
    frozen = dict(registration_sha256=registered, attempts=[r["evidence_sha256"] for r in rows])
    if seal:
        write(root / "seal.json", frozen)
    else:
        require(read(root, "seal.json") == frozen)
    return rows


def seal_panel(root, *, prior=None, plan=None):
    return _panel(private(root), prior, plan, set(), seal=True)


def load_panel(root, *, prior=None, plan=None):
    """Recheck sealed evidence and disjointness. Never pass reference fields to predictors."""
    return _panel(private(root), prior, plan, set())
