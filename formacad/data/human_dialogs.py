"""Fixed independent writer panel. Nothing collected here is training material."""

import hashlib
import json
from pathlib import Path

from formacad.data.private_io import private_output, read_unique
from formacad.kernel.axial_program import require, validate

WRITERS = 8
FIELDS = ("width", "height", "diameter")
LABELS = ["ask"] + [field + sign for field in FIELDS for sign in "+-"]
GUIDE = """Independent writer pilot

Give each of eight new writers one different writer file. Keep their identities
separate and private. Exclude anyone who contributed earlier text, saw the
training examples or helped develop the model. Do not show model outputs.
Freeze the models and decision thresholds before collection.

Writers should follow the instructions inside their file. Return each file
under its original name. Collect all eight without coaching, model assistance
or selecting answers. Check independence against previous contributors and
complete curator.json. Keep all records outside Git.

Run the blind command. Give only readback.json to an independent reader.
They infer the requested edits without the task descriptions or predictions.
Return the completed file unchanged apart from responses and consent.
Run validate. Report every attempt against assigned intent and disclose
reader disagreement. Never train or tune on these answers.

From the project directory use your Python environment and replace DIR with
this private folder.

python -m formacad.cli.human_dialogs blind DIR
python -m formacad.cli.human_dialogs validate DIR
"""
CURATOR = dict(
    distinct_new_writers_verified=False, models_and_policy_frozen_before_collection=False
)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def tasks(index):
    field, other, last = (FIELDS[(index + i) % 3] for i in range(3))
    reverse = "-" if index % 2 == 0 else "+"
    goals = [
        (f"Request a larger {field}. Then confirm without repeating the edit.", field + "+"),
        (f"Request a smaller {field}. Copy the EXACT second turn from task one.", field + "-"),
        (
            f"Request a smaller {other}. Then change your mind and request a larger {other}.",
            other + "+",
        ),
        (f"Request a larger {field}. Then replace that request with a smaller {last}.", last + "-"),
        (
            f"Leave two alternatives open (larger {other} or smaller {last}). Then agree without choosing.",
            "ask",
        ),
        (f"Request a {'larger' if reverse == '+' else 'smaller'} {last}. Then cancel.", "ask"),
    ]
    return goals


def packet(index):
    height = 20 + 2 * index
    program = validate(
        dict(
            solid="box",
            through=True,
            center=[2, -3, 5],
            width=141 + index,
            length=64,
            height=height,
            diameter=9 + index,
            depth=height,
        )
    )
    return dict(
        schema="formacad.private.dialog-pilot.v1",
        split="evaluation_only",
        instructions=(
            "Imagine a rectangular block with a centered round through hole. Width and height "
            "refer to the block. Diameter refers to the hole. Each task starts again from the "
            "same block. The change amount is already set in mm. Write two short English messages "
            "as you would actually speak to a CAD assistant. Nothing happens between messages. "
            "Use your own words, no AI or personal details. Replace the two blank strings in turns "
            "for every task (512 UTF-8 bytes each). Only if true, set both declarations to true. "
            "Your text stays private for local evaluation. Only aggregate scores may be shared."
        ),
        program=program,
        amount_mm=0.5 + 0.25 * (index % 4),
        authored_independently_without_assistance=False,
        consent_local_evaluation=False,
        tasks=[dict(goal=goal, turns=["", ""]) for goal, _ in tasks(index)],
    )


def write(path, value):
    with path.open("x") as stream:
        path.chmod(0o600)
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def prepare(root):
    root = Path(root)
    private_output(root)
    (root / "START.txt").write_text(GUIDE)
    write(root / "curator.json", CURATOR)
    for index in range(WRITERS):
        write(root / f"writer-{index + 1}.json", packet(index))


def read(root, name):
    path = root / name
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size < 1_000_000,
        "missing or invalid private response",
    )
    return read_unique(path)


def responses(root):
    require(
        not any((parent / ".git").exists() for parent in (root.resolve(), *root.resolve().parents)),
        "private evaluation must stay outside git",
    )
    require(
        canonical(read(root, "curator.json")) == canonical(dict.fromkeys(CURATOR, True)),
        "missing curator checks",
    )
    records = {}
    for index in range(WRITERS):
        actual = read(root, f"writer-{index + 1}.json")
        expected = packet(index)
        expected.update(
            authored_independently_without_assistance=True, consent_local_evaluation=True
        )
        for j, (_, label) in enumerate(tasks(index)):
            turns = actual["tasks"][j]["turns"]
            require(
                type(turns) is list
                and len(turns) == 2
                and all(type(t) is str and t.strip() and len(t.encode()) <= 512 for t in turns),
                "invalid turns",
            )
            expected["tasks"][j]["turns"] = turns
            visible = dict(program=expected["program"], amount=expected["amount_mm"], turns=turns)
            key = hashlib.sha256(canonical(visible).encode()).hexdigest()
            require(key not in records, "duplicate dialogue within design")
            records[key] = dict(group=index, label=label, **visible)
        require(canonical(expected) == canonical(actual), "changed assignment or missing consent")
        first, second = (row["turns"] for row in actual["tasks"][:2])
        require(
            first[1] == second[1] and first[0].strip().casefold() != second[0].strip().casefold(),
            "opposite instructions must have identical replies and different first turns",
        )
    return records


def readback(records):
    return dict(
        instructions="Infer the final edit from both messages. Amount is supplied in mm. "
        "Use + for increase and - for decrease. Use ask for unclear, cancelled or unsupported. "
        "Choose one allowed answer per item. Confirm both declarations only if true. "
        "Private local evaluation only. Only aggregates may be shared.",
        allowed=LABELS,
        independent_and_blind=False,
        consent_local_evaluation=False,
        items=[
            dict(key=key, **{k: records[key][k] for k in ("program", "amount", "turns")}, answer="")
            for key in sorted(records)
        ],
    )


def blind(root):
    root = Path(root)
    write(root / "readback.json", readback(responses(root)))


def _checked(root):
    root = Path(root)
    records = responses(root)
    actual = read(root, "readback.json")
    expected = readback(records)
    expected.update(independent_and_blind=True, consent_local_evaluation=True)
    disagreements = 0
    for i, item in enumerate(expected["items"]):
        answer = actual["items"][i]["answer"]
        require(answer in LABELS, "missing reader judgment")
        item["answer"] = answer
        disagreements += answer != records[item["key"]]["label"]
    require(canonical(actual) == canonical(expected), "stale or unconfirmed readback")
    return list(records.values()), dict(
        writers=WRITERS, dialogues=len(records), reader_disagreements=disagreements
    )


def checked(root):
    try:
        return _checked(root)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise ValueError("private panel incomplete or invalid") from None


def load(root):
    """Always retain assigned intent and every attempt, even when the reader disagrees."""
    return checked(root)[0]
