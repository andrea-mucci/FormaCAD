"""One physical second observation, budgeted before receiving any new rays."""

import math

from formacad.eval import resolution
from formacad.kernel.axial_program import require
from formacad.solvers.opening_choice import STEPS


def request(code, windows, scores, pitch):
    """Return one position in the window list, or abstain.

    Select on the continuous draft and native specialist only. A pattern
    gets one vote from its first copy. A second view pair of that copy
    can inform the shared operation, but no other copies are scanned.
    """
    require(math.isfinite(pitch) and pitch > 0, "invalid native pitch")
    choices = []
    seen = set()
    for pos, window in enumerate(windows):
        i = window.index
        if i in seen:
            continue
        seen.add(i)
        row = code[i]
        probs = scores[i]
        span = resolution.minor_span(row) / pitch
        require(
            math.isfinite(span)
            and span > 0
            and all(0 <= p <= 1 for p in probs.values())
            and abs(sum(probs.values()) - 1) < 1e-5,
            "invalid opening evidence",
        )
        best = max(probs, key=probs.get)
        step = row[0] in STEPS or sum(probs[k] for k in STEPS) >= 0.2
        conflict = best != row[0]
        confidence = probs[best]
        # Include a size margin for error in the fitted diameter. A
        # confident agreement on a broad pocket rarely needs another view.
        if span < 10 or step or conflict or confidence < 0.85:
            priority = (step and span < 10, span < 10, step, conflict, -confidence, -pos)
            choices.append((priority, pos))
    return max(choices)[1] if choices else None
