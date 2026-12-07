"""Common local storage boundary for release, review and evaluation commands."""

import json
from pathlib import Path


def read_unique(path):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate JSON field")
        return dict(items)

    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def private_output(path):
    resolved = path.resolve()
    if resolved.is_relative_to(Path(__file__).resolve().parents[2]) or any(
        (parent / ".git").exists() for parent in (resolved, *resolved.parents)
    ):
        raise ValueError("choose a fresh destination outside version control")
    path.mkdir(mode=0o700, parents=True)


def study_results(output, evidence, summary, *, verify):
    """Write once or check both JSON artifacts, preserving types and rejecting duplicate keys."""
    for name, value in (("evidence", evidence), ("summary", summary)):
        path = output / f"{name}.json"
        payload = json.dumps(value, allow_nan=False)
        if verify:
            actual = json.dumps(read_unique(path), sort_keys=True, allow_nan=False)
            expected = json.dumps(json.loads(payload), sort_keys=True, allow_nan=False)
            if actual != expected:
                raise ValueError("changed study evidence or summary")
        else:
            with path.open("x") as stream:
                stream.write(payload)


def disable_crash_dumps():
    """Prevent Linux crash handlers from collecting private inference memory."""
    import sys

    if sys.platform.startswith("linux"):
        import ctypes

        # PR_SET_DUMPABLE applies only to this process. A zero core size limit
        # alone does not prevent a piped crash handler from receiving a dump.
        if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot disable inference crash dumps")
