"""Opt-in local FCL interpreter. The default CLI retains the prior reader."""

import json
import sys

from .interpretation import Interpreter
from .session import Session


class Preview(Session):
    reader_type = Interpreter
    version = "FCL/0.20 supervised preview"

    def _local(self, text, revision):
        local = self.reader.start(text, {}, {}, revision)
        if local["status"] != "hold":
            return local
        return super()._local(text, revision)


if __name__ == "__main__":
    session = Preview()
    for line in sys.stdin:
        print(json.dumps(session.request(line), allow_nan=False), flush=True)
