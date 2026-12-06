"""Recreate the six-turn example from a neural proposal and check every saved turn."""

import argparse
from pathlib import Path

from . import cad_request, chat10, dialog10, example9, gen10
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
PART = example9.PART


def build(root):
    expected = dialog10.load(ROOT / "results/gen10/conversation/session.json")
    proposal = cad_request.propose(PART, "gen10")
    require(
        not proposal.get("clarification")
        and gen10.replay(proposal) == proposal["request"] == expected["initial"],
        "Review the changed initial interpretation",
    )
    # This fixture has an independently specified target. Interactive callers
    # review their own proposal before beginning an editing session.
    commands = iter([r["text"] for r in expected["history"]] + ["/quit"])
    state = chat10.run(dialog10.start(proposal["request"]), root, lambda _: next(commands))
    # The fixture stores whole millimetres as integers. Predictions store
    # floats. Verify each session's own byte-sensitive digests by replay,
    # then compare all graphs, decisions and changes numerically.
    require(
        dialog10.load(root / f"turn-{len(state['history']):03d}/session.json") == state,
        "Generated session failed replay",
    )

    def semantic(session):
        return session | dict(
            history=[
                {k: v for k, v in row.items() if k != "request_sha256"}
                for row in session["history"]
            ]
        )

    require(
        semantic(state) == semantic(expected),
        "Conversation differs from the verified native example",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
