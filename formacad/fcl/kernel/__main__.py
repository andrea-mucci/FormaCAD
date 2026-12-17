"""Isolated CAD worker for one local program."""

import json
import sys

from . import validate

if __name__ == "__main__":
    print(json.dumps(validate(sys.stdin.read(513)), allow_nan=False))
