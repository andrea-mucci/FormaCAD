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
