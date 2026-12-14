"""Apply a window classifier to a fitted draft. Edits use only observed scan evidence."""

from itertools import product

from formacad.kernel.axial_program import require
from formacad.solvers import (
    gated_search,
    local_search,
    opening_choice,
    precision,
    surface_fit,
)

# None denotes the control with that action disabled. Test confidence cutoffs
# independently of the numerical optimizer and of every confirmation panel.
CHANGE = (None, 0.5, 0.7, 0.85, 0.95)
NONE = (None, 0.5, 0.8, 0.95)
EXTRA = ("step_sibling", "count", "remove")


def variants():
    for change, none, extra in product(CHANGE, NONE, gated_search.subsets(EXTRA)):
        yield dict(change=change, none=none, extra=list(extra))


def key(option):
    return "/".join([str(option["change"]), str(option["none"]), *option["extra"]])


def continuous(scene, raw, numeric, saved=None):
    if saved is not None:
        if not saved["base"]["code"]:
            return None, None
        base = scene.render(**saved["base"])
        details, repair = dict(trials=saved["trials"]), saved["repair"]
    else:
        start, _, repair = local_search.repair(raw)
        if start is None:
            return None, None
        base, details = precision.continuous(scene, start)
    if numeric:
        base, _ = opening_choice.numeric_steps(scene, base, details, numeric)
    return base, repair


def alternatives(scene, base):
    """Make only paired sibling comparisons, independent of the classifier."""
    _, held = opening_choice.partitions(scene.fit)
    records, questions = [], set()
    pitch = float(scene.obs["pitch_mm"])
    for row in local_search.comparisons(
        scene, base, enabled={"count", "remove", "sibling"}, held=held
    ):
        i = row["index"]
        if row["action"] == "sibling":
            entry = base.code[i]
            step = entry[0] in opening_choice.STEPS
            if row.get("failed") or abs(row["fair"]["margin"]) < 0.4:
                questions.add("step_type" if step else "bottom_type")
                if opening_choice.width(entry) < 12 * pitch:
                    questions.add("small_type")
            if not step or row.get("failed") or row["gain"] < 0.4:
                continue
            row["action"] = "step_sibling"
        if not row.get("failed") and row["gain"] > 0.1:
            records.append(
                dict(
                    action=row["action"],
                    index=i,
                    end=row["end"],
                    candidate=row["candidate"],
                    gain=row["gain"],
                )
            )
    return records, sorted(questions)


def _reseed(scene, base, i, block, kind):
    rays, span = precision._entry_rays(scene, base, i)
    pitch = float(scene.obs["pitch_mm"])
    if kind in ("slot", "pocket"):
        mouth, floor, *_ = opening_choice._start(block, rays, span, pitch)
        current = block[0]
        a, b = current[4:6] if current[0] in ("slot", "pocket") else (mouth, mouth)
        if kind == "slot":
            a, b = max(a, b + 0.01), min(a, b)
        seed = [[kind, *current[1:4], a, b, floor], *block[1:]]
    else:
        seed = next(
            value for name, value in opening_choice.seeds(block, rays, span, pitch) if name == kind
        )
    initial = opening_choice._legal_depth(seed, span)
    refined = opening_choice._legal_depth(opening_choice._fit_block(rays, initial), span)
    rows = base.code.copy()
    rows[i : i + len(block)] = refined
    return rows


def proposals(scene, base, scores):
    """One proposal per opening. The classifier selects the kind before local fitting."""
    _, held = opening_choice.partitions(scene.fit)
    records = []
    for i, block in surface_fit._blocks(base.code):
        probabilities = scores[i]
        best = max(probabilities, key=probabilities.get)
        if best in (block[0][0], "other"):
            continue
        action = "none" if best == "none" else "change"
        confidence = probabilities[best]
        if confidence <= (NONE if action == "none" else CHANGE)[1]:
            continue
        end = i + len(block)
        try:
            code = (
                base.code[:i] + base.code[end:]
                if best == "none"
                else _reseed(scene, base, i, block, best)
            )
            trial = scene.render(code, base.tilt)
            evidence = local_search.compare(scene.depth, scene.seen, base.image, trial.image, held)
            if evidence["margin"] >= 0:
                records.append(
                    dict(
                        index=i,
                        end=end,
                        action=action,
                        confidence=confidence,
                        candidate=code,
                        gain=evidence["margin"],
                    )
                )
        except (RuntimeError, ValueError, ArithmeticError, IndexError):
            # A failed refit cannot authorize an edit.
            continue
    return records


def choose(records, option):
    """Resolve overlaps in favour of the classifier, then the best supported extra edit."""
    picked = {}
    for j, r in enumerate(records):
        action = r["action"]
        if action in EXTRA:
            if action not in option["extra"]:
                continue
            previous = picked.get(r["index"])
            if previous is not None:
                prior = records[previous]
                if prior["action"] not in EXTRA or prior["gain"] >= r["gain"]:
                    continue
        elif option[action] is None or r["confidence"] <= option[action]:
            continue
        picked[r["index"]] = j
    return tuple(picked[i] for i in sorted(picked, reverse=True))


def apply(scene, base, records, picked):
    if not picked:
        return base, False
    rows = base.code.copy()
    for j in picked:
        record = records[j]
        i, end, candidate = record["index"], record["end"], record["candidate"]
        rows[i:end] = candidate[i : len(candidate) - (len(base.code) - end)]
    try:
        draft = scene.render(rows, base.tilt)
        _, held = opening_choice.partitions(scene.fit)
        evidence = local_search.compare(scene.depth, scene.seen, base.image, draft.image, held)
        require(evidence["margin"] >= 0, "combined edit contradicted by scan")
        return draft, False
    except Exception:
        return base, True


def signals(scores, repaired, conflict, removed, weak, code, pitch):
    uncertain = list(weak)
    if gated_search.tiny(code, pitch):
        uncertain.append("tiny_step")
    other = max((p["other"] for p in scores.values()), default=0.0)
    confidence = min((max(p.values()) for p in scores.values()), default=1.0)
    unsupported = any(p["other"] == max(p.values()) for p in scores.values())
    return dict(
        mandatory=bool(unsupported or conflict or removed or (repaired and repaired["removed"])),
        unsupported=unsupported,
        uncertain=uncertain,
        confidence=confidence,
        other=other,
    )
