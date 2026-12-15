"""One offline card set per volunteer. Keep all forms and replies outside Git."""

import argparse
from dataclasses import dataclass
import hashlib
from html import escape
import json
import os
from pathlib import Path
import random
import re
import secrets
import stat

from formacad.data import private_io
from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required
from formacad.kernel import design


SCHEMA = "formacad.writer-eval.v1"
FAMILIES = ("plate", "ring", "planter", "shaft")
# Bounds in whole millimetres, except fit quantities in hundredths and pattern counts.
# A designated length gets a nonzero thousandths digit outside the usual training grids.
_HEADINGS = {
    "plate": "Rectangular plate",
    "drill": "Through hole at each corner",
    "pocket": "Round pocket at top centre",
    "ring": "Ring",
    "seat": "Concentric seat, flush at both ends",
    "planter": "Cylindrical planter",
    "spiral": "Raised spiral ribs",
    "drain": "Evenly spaced drains through the base",
    "saucer": "Matching saucer",
    "shaft": "Centred shaft",
    "bushings": "Opposed pair of flanged bushings, flanges outside",
    "housing": "Round housing",
    "spacer": "Matching sleeve spacer filling the gap between the barrels",
}
_FIT = {
    "clearance": ("Diametral clearance at each fit", 42, 84),
    "tolerance": ("Symmetric tolerance per mating diameter", 3, 9),
}
_DIMENSIONS = {
    "plate": {
        "length": ("Length along X", 105, 156),
        "width": ("Width along Y", 64, 99),
        "thickness": ("Stock thickness", 9, 17),
    },
    "drill": {
        "bore": ("Hole diameter", 4, 8),
        "inset": ("Hole centre from each adjacent edge", 11, 16),
    },
    "pocket": {
        "diameter": ("Pocket diameter", 16, 29),
        "depth": ("Pocket depth", 2, 6),
    },
    "ring": {
        "diameter": ("Ring outside diameter", 39, 68),
        "bore": ("Ring inside diameter", 12, 27),
        "height": ("Common height", 10, 28),
    },
    "seat": {"wall": ("Seat wall thickness", 4, 8), **_FIT},
    "planter": {
        "diameter": ("Cylinder outside diameter before decoration", 86, 145),
        "height": ("Pot height", 80, 146),
        "wall": ("Side wall thickness", 3, 5),
        "floor": ("Floor thickness", 5, 9),
    },
    "spiral": {
        "ribs": ("Number of ribs", 5, 10),
        "twist": ("Total twist from bottom to top, viewed from above", 30, 95),
    },
    "drain": {"drains": ("Number of drains", 4, 9), "bore": ("Drain diameter", 4, 7)},
    "saucer": {"clearance": ("Radial gap to outermost surface of pot", 1, 4)},
    "shaft": {"diameter": ("Shaft diameter", 16, 34), "length": ("Shaft length", 120, 166)},
    "bushings": {
        "wall": ("Radial bushing wall", 3, 6),
        "height": ("Barrel length excluding flange", 12, 19),
        "flange": ("Flange thickness", 2, 5),
        **_FIT,
    },
    "housing": {"span": ("Housing length", 52, 86), "shell": ("Housing wall", 6, 9)},
    "spacer": {},
}
_ANCHOR = {"plate": "length", "ring": "height", "planter": "floor", "shaft": "diameter"}
_EXTRA = {
    "plate": "Outside corners rounded to a radius of 3 mm",
    "ring": "Straight keyway along the ring bore, 3 mm wide and 1 mm deep",
    "planter": "Two opposing loop handles at the rim",
    "shaft": "Axial through bore of 5 mm diameter in the shaft",
}


@dataclass(frozen=True)
class Card:
    group: str
    base: Program
    omitted: str | None

    @property
    def family(self):
        return self.base.ops[0]

    @property
    def target(self):
        return self.base if self.group == "positive" else None

    def render(self):
        headings = [_HEADINGS[op] for op in self.base.ops]
        if self.group == "unsupported":
            headings.append(_EXTRA[self.family])
        rows = []
        for op in self.base.ops:
            for field, (label, _, _) in _DIMENSIONS[op].items():
                if field == self.omitted:
                    continue
                value = self.base.values[field]
                if field == "twist":
                    direction = "counterclockwise" if value > 0 else "clockwise"
                    amount = f"{abs(value):g}° {direction}"
                elif field in ("ribs", "drains"):
                    amount = str(value)
                else:
                    amount = f"{value:g} mm"
                rows.append(f"<tr><th scope=row>{escape(label)}</th><td>{amount}</td></tr>")
        title, *features = headings
        items = "".join(f"<li>{escape(name)}</li>" for name in features)
        return f"<h2>{title}</h2><ul>{items}</ul><table>{''.join(rows)}</table>"


def cards(seed, index):
    """Regenerate the private key from issued randomness, never from a writer's text."""
    rng = random.Random(seed)
    plan = [(family, "positive") for family in FAMILIES]
    plan += [(FAMILIES[index % 4], "missing"), (FAMILIES[(index + 2) % 4], "unsupported")]
    rng.shuffle(plan)
    result = []
    for family, group in plan:
        ops = rng.choice([ops for ops in ASSEMBLY_PROGRAMS if ops[0] == family])
        values = {}
        for op in ops:
            for field, (_, low, high) in _DIMENSIONS[op].items():
                number = rng.randint(low, high)
                if field == _ANCHOR[family]:
                    number += rng.choice((0.125, 0.375, 0.625, 0.875))
                elif op in ("seat", "bushings") and field in _FIT:
                    number /= 100
                elif field == "twist":
                    number *= rng.choice((-1, 1))
                values[field] = number
        base = Program(ops, values)
        design.validate(base)
        omit = None
        if group == "missing":
            omit = rng.choice([f for f in required(ops) if f != _ANCHOR[family]])
        result.append(Card(group, base, omit))
    return result


def _packet(seed, batch):
    # Bind the blind token to the exact cards and their order. A changed generator
    # must fail closed instead of silently reassigning an old response.
    digest = hashlib.sha256(seed.encode())
    for card in batch:
        digest.update(card.render().encode())
        digest.update(card.group.encode())
        digest.update(json.dumps(card.base.to_dict(), sort_keys=True).encode())
    return digest.hexdigest()[:32]


_PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline';
 style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FormaCAD · Writing study</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#172f35;font:17px/1.5 system-ui}
main{width:min(44rem,94%);margin:2rem auto 5rem}h1,h2{line-height:1.15;margin:.5rem 0}
article,footer{margin-top:1.4rem;padding:clamp(1rem,4vw,2rem);background:white;
 border:1px solid #c9d6d4;border-radius:12px}strong,small{color:#17665b;font-weight:650}
table{width:100%;border-collapse:collapse;font-size:.94rem;margin-bottom:1.4rem}
th,td{text-align:left;padding:.45rem;border-bottom:1px solid #dee5e4}
th{font-weight:450}td{text-align:right;font-variant-numeric:tabular-nums;font-weight:650}
textarea{width:100%;padding:.75rem;font:inherit;border:1px solid #819795;border-radius:6px}
button{color:white;background:#096357;border:0;border-radius:6px;padding:.8rem 1rem;font:inherit}
label{display:block;margin:.7rem 0}output{display:block;margin-top:1rem}
</style>
<main><strong>FORMACAD &nbsp; / &nbsp; OFFLINE WRITING STUDY</strong>
<h1>How would you ask for these designs?</h1>
<p>Write one short English request per card in your own words, as if asking a CAD assistant.
Include the features and exact measurements shown, with units. Leave any unspecified details open.
Use no AI assistance, sample prompts, names, personal information or private project details.</p>
<p>Participation is voluntary. This page sends nothing and has no autosave.
You can close it without returning a file. Work offline on a private device.</p>
<noscript>Enable JavaScript locally to save a response.</noscript>
<form autocomplete="off">
__CARDS__
<footer><h2>Save your responses</h2>
<p>The downloaded file contains your six requests, consent and a random form code.
Return it privately to the study organiser only if you wish to participate.
The organiser can remove your submission using the file code.</p>
<label><input required type="checkbox" id="original">
I wrote these English requests myself, without AI or personal information.</label>
<label><input required type="checkbox" id="consent">
I agree to local storage and use of my requests only to evaluate FormaCAD.
Only aggregate results may be shared. No training, uploads or publication of my text.</label>
<button>Download private JSON</button><output aria-live="polite"></output></footer></form></main>
<script>
const form = document.querySelector("form");
form.addEventListener("submit", event => {
  event.preventDefault();
  const answers = Array.from(form.querySelectorAll("textarea"), field => field.value.trim());
  const message = form.querySelector("output");
  if (answers.some(text => !text || /@|:\/\/|www\./i.test(text))) {
    message.textContent = "Fill every card and remove contact details and web links.";
    return;
  }
  const reply = {schema:"__SCHEMA__", packet:"__PACKET__", answers,
    original_english:form.elements.original.checked, local_evaluation_only:form.elements.consent.checked};
  const link = document.createElement("a");
  link.download = "formacad-response.json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(reply)], {type:"application/json"}));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  message.textContent = "Check your downloads. Nothing was sent.";
});
</script></html>"""


def _form(packet, batch):
    sections = [
        f"<article><small>CARD {i} / {len(batch)}</small>{card.render()}"
        f'<label for="q{i}">Your request for card {i}</label>'
        f'<textarea id="q{i}" required rows="5" spellcheck="false" maxlength="2048"></textarea>'
        "</article>"
        for i, card in enumerate(batch, 1)
    ]
    return (
        _PAGE.replace("__CARDS__", "".join(sections))
        .replace("__PACKET__", packet)
        .replace("__SCHEMA__", SCHEMA)
    )


def _outside_git(path):
    for location in (path.absolute(), path.resolve()):
        if location.is_relative_to(Path(__file__).resolve().parents[1]) or any(
            (directory / ".git").exists() for directory in (location, *location.parents)
        ):
            raise ValueError("use a private path outside Git")


def _private(path, *, folder=False):
    _outside_git(path)
    info = path.lstat()
    correct_kind = (
        stat.S_ISDIR(info.st_mode)
        if folder
        else (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 262144)
    )
    if not correct_kind or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("use owner-only directories and regular, private files")


def _write(path, content):
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8"
    ) as file:
        file.write(content)


def _read(path):
    _private(path)
    try:
        return private_io.read_unique(path)
    except (ValueError, RecursionError):
        raise ValueError("invalid private JSON") from None


def export(root, writers=1):
    """Issue fresh forms without any request text, reference programs or answer labels."""
    root = Path(root)
    if type(writers) is not int or not 1 <= writers <= 1000:
        raise ValueError("choose a writer count between 1 and 1000")
    _outside_git(root)
    private_io.private_output(root)
    (root / "responses").mkdir(mode=0o700)
    seeds = []
    for index in range(writers):
        seed = secrets.token_hex(16)
        batch = cards(seed, index)
        for card in batch:
            if card.target:
                design.build(card.target)
        packet = _packet(seed, batch)
        _write(root / f"form-{index + 1:03}.html", _form(packet, batch))
        seeds.append(seed)
    _write(root / "issued.json", json.dumps(seeds))


def _registry(root):
    _private(root, folder=True)
    _private(root / "responses", folder=True)
    seeds = _read(root / "issued.json")
    if (
        type(seeds) is not list
        or not 1 <= len(seeds) <= 1000
        or any(type(s) is not str or not re.fullmatch("[0-9a-f]{32}", s) for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("invalid form registry")
    issued = {}
    for index, seed in enumerate(seeds):
        batch = cards(seed, index)
        issued[_packet(seed, batch)] = (hashlib.sha256(seed.encode()).hexdigest(), batch)
    return issued


def _validate(reply, issued):
    expected = {"schema", "packet", "original_english", "local_evaluation_only", "answers"}
    if (
        type(reply) is not dict
        or set(reply) != expected
        or reply["schema"] != SCHEMA
        or reply["original_english"] is not True
        or reply["local_evaluation_only"] is not True
    ):
        raise ValueError("require the original response format and both consent checks")
    packet = reply["packet"]
    if type(packet) is not str or packet not in issued:
        raise ValueError("unrecognised or changed card set")
    key, batch = issued[packet]
    answers = reply["answers"]
    if (
        type(answers) is not list
        or len(answers) != len(batch)
        or any(
            type(t) is not str
            or not t.strip()
            or len(t) > 2048
            or re.search(r"@|://|www\.|[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]", t, re.I)
            for t in answers
        )
        or len({t.strip() for t in answers}) != len(batch)
    ):
        raise ValueError("require six distinct short requests without links or contact information")
    return [
        (key, text, card.target, card.group, card.family)
        for text, card in zip(answers, batch, strict=True)
    ]


def ingest(root, file):
    """Accept an issued form once. Only the original form determines the reference answers."""
    root = Path(root)
    issued = _registry(root)
    reply = _read(Path(file))
    _validate(reply, issued)
    _write(root / "responses" / (reply["packet"] + ".json"), json.dumps(reply))


def load(root):
    """Return private evaluation rows in memory. Never print or persist rows in reports."""
    root = Path(root)
    issued = _registry(root)
    rows = []
    for path in sorted((root / "responses").iterdir()):
        reply = _read(path)
        batch = _validate(reply, issued)
        if path.name != reply["packet"] + ".json":
            raise ValueError("unexpected response filename")
        rows.extend(batch)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("export", "ingest", "status"):
        command = commands.add_parser(action)
        command.add_argument("root", type=Path)
        if action == "export":
            command.add_argument("--writers", type=int, default=1)
        if action == "ingest":
            command.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        private_io.disable_crash_dumps()
        if args.action == "export":
            export(args.root, args.writers)
            print(f"Offline forms created: {args.writers}")
        elif args.action == "ingest":
            ingest(args.root, args.file)
            print("One response accepted for local evaluation.")
        else:
            rows = load(args.root)
            print(f"Accepted forms: {len({r[0] for r in rows})}. Requests: {len(rows)}.")
    except FileExistsError:
        parser.exit(1, "Destination already exists. Replacing it is disabled.\n")
    except OSError:
        parser.exit(1, "Check ownership, location and permissions of private files.\n")
    except ValueError as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
