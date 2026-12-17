"""One trusted local host, one revision, no sockets or persistent conversation state."""

import json
import os
import secrets
import subprocess
import sys
import tempfile

from .assertions import split
from .console import channels, unique
from .decision import FAIL
from .fusion import MODELS
from .resolution import fully_bound, local_ledger
from .review import BLOCK, hold, review_state
from .spec import Design, envelope, require
from .verifier import Semantic


def validate(line):
    """The worker accepts only a finite canonical program. Never send it source text."""
    design = Design.parse(line)
    envelope(design)
    # The parent owns cleanup even if a CAD worker crashes or times out.
    with tempfile.TemporaryDirectory(prefix="fcl-") as work:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "formacad.fcl.kernel"],
            env=dict(os.environ, TMPDIR=work),
            input=line.encode("ascii"),
            capture_output=True,
            check=True,
            timeout=240,
        )
    return json.loads(proc.stdout)


class Session:
    reader_type = Semantic
    version = "FCL/0.19 supervised preview"

    def __init__(self):
        self.reader = self.reader_type()
        self.waiting = None

    def _local(self, text, revision):
        body, _ = split(text)
        if local_ledger(body) is not None or fully_bound(body) is not None:
            return self.reader.start(text, {}, {}, revision)
        return None

    def _need(self, state, tasks):
        token = secrets.token_urlsafe(24)
        self.waiting = (token, state, tasks)
        return dict(
            status="needs_evidence",
            token=token,
            revision=state["revision"],
            models=list(MODELS),
            tasks=list(tasks),
            approved=False,
        )

    def _advance(self, message):
        pending, self.waiting = self.waiting, None
        keys = set(message)
        rev = message["revision"]
        require(type(rev) is str and 0 < len(rev) <= 256)
        if keys == {"revision", "key", "reply"} and not pending:
            return self.reader.answer(message["key"], message["reply"], {}, {}, rev)
        self.reader = self.reader_type()
        if keys == {"request", "revision"}:
            local = self._local(message["request"], rev)
            if local is not None:
                return local
            return self._need(message, ("audit",))
        require(pending is not None)
        token, state, tasks = pending
        require(
            keys == {"revision", "token", *tasks}
            and token == message["token"]
            and state["revision"] == rev
        )
        for t in tasks:
            state[t] = channels(message[t])
            require(set(state[t]) == set(MODELS))
        if tasks == ("audit",):
            statuses = [review_state(s) for s in state["audit"].values()]
            if sum(s in BLOCK for s in statuses) >= 2 or all(
                s in (*BLOCK, "invalid") for s in statuses
            ):
                return hold("blocking or missing review")
            return self._need(state, ("inventory", "pointer"))
        drafts = state["inventory"] | {-m: p for m, p in state["pointer"].items()}
        return self.reader.start(state["request"], drafts, state["audit"], rev)

    def request(self, raw):
        try:
            require(type(raw) is str and len(raw) <= 16384)
            message = json.loads(raw, object_pairs_hook=unique)
            require(type(message) is dict)
            out = self._advance(message)
            require(out["approved"] is False)
            if out["status"] == "advisory":
                receipt = validate(out["line"])
                require(
                    receipt["status"] == "preview"
                    and receipt["result"]["direct"]
                    and receipt["result"]["step"]
                )
                out.update(geometry=receipt, revision=Design.parse(out["line"]).rev)
            return dict(out, reader=self.version)
        except FAIL + (OSError, subprocess.SubprocessError):
            self.waiting = None
            self.reader = self.reader_type()
            return hold("invalid request, stale evidence or failed geometry")
