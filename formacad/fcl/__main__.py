"""Read one JSON message per line. All proposals require supervision."""

import json
import sys

from .session import Session

if __name__ == "__main__":
    session = Session()
    for line in sys.stdin:
        print(json.dumps(session.request(line), allow_nan=False), flush=True)
