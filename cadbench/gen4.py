"""Search several readings and operation partitions, then select and clarify executable CAD."""

from copy import deepcopy
import re
from . import evidence4, features4, finish4, gen, gen2, gen3, search4
from .hybrid_native import require


def replay(a):
    base = (
        features4.stock(a["stock_text"])
        if a["route"] == "stock"
        else dict(request=gen2.replay(a), bindings=[], questions=[])
    )
    return finish4.apply(features4.apply(base, a.get("feature_spec")), a.get("finish_spec"))[
        "request"
    ]


def readings(prompt):
    variants = search4.readings(prompt)
    if len(variants) > 1:
        return variants
    prompt = variants[0][1]
    distance = re.search(
        r"(?<![\w.+-])(?:either\s+)?([+-]?\d+(?:\.\d+)?)(?:\s*(mm|cm|in))?\s+or\s+([+-]?\d+(?:\.\d+)?)\s*(mm|cm|in)\b",
        prompt,
        re.I,
    )
    if distance:
        first, unit, second, last = distance.groups()
        return [
            (v, prompt[: distance.start()] + v + prompt[distance.end() :])
            for v in (first + " " + (unit or last), second + " " + last)
        ]
    attachment = re.search(r"\b(on|in) the boss\b", prompt, re.I)
    if attachment and len(re.findall(r"\bboss\b", prompt[: attachment.start()], re.I)) == 2:
        return [
            (
                v + " boss",
                prompt[: attachment.start()]
                + attachment[1]
                + " the "
                + v
                + " boss"
                + prompt[attachment.end() :],
            )
            for v in ("first", "second")
        ]
    # Enumerate a missing slot direction only when neither axis is described.
    if (
        re.search(r"\bslot\b", prompt, re.I)
        and not re.search(
            r"\b(?:horizontal|vertical|oriented|along|parallel|aligned|runs?|running|axis|rotation|rotated)\b|\b[xy][ -]slot",
            prompt,
            re.I,
        )
        and len(re.findall(r"\bslot\b", prompt, re.I)) == 1
    ):
        return [
            (d, re.sub(r"\bslot\b", d + " slot", prompt, flags=re.I))
            for d in ("horizontal", "vertical")
        ]
    return variants


def hint(prompt, reason, adviser=None):
    if re.search(r"\bboss\b", prompt, re.I) and re.search(
        r"parent|attach|more than one boss", reason, re.I
    ):
        return "Which earlier boss should carry the cut? Specify its feature number or position."
    from . import human4

    if adviser is not None:
        prediction = adviser.predict(prompt)
        if prediction["offer"]:
            return human4.QUESTIONS[prediction["label"]]
        return "Which operation, reference edges and signed dimensions should define each feature?"
    return (
        human4.suggest(prompt)
        or "Which operation, reference edges and signed dimensions should define each feature?"
    )


class Parser:
    def __init__(self, segment_weights=None, intent_weights=None, guard=True, check_bore=True):
        self.guard = guard
        self.check_bore = guard and check_bore
        from . import human4, segment3

        base = gen3.load()
        self.learned = base.learned
        self.previous = base.previous
        self.adviser = human4.load(intent_weights) if intent_weights else None
        if segment_weights:
            self.learned.segment = segment3.load(segment_weights)

    def split_extensions(self, text):
        remaining, finish = finish4.split(text)
        remaining, spec = features4.split(remaining)
        if finish and spec:
            require(
                text.strip().removesuffix(".").endswith(finish["text"]),
                "Place the exterior finish last, after the sketch or pattern.",
            )
        return remaining, spec, finish, []

    def interpretations(self, prompt):
        return (evidence4.choices(prompt) if self.guard else None) or readings(prompt)

    def additional(self, text):
        return None

    def decoders(self):
        return [("whole program", self.additional)]

    def select(self, proposals, attempted, errors, prompt):
        return search4.select(proposals, attempted, errors, prompt)

    include_previous = True

    def inspect(self, prompt):
        require(
            isinstance(prompt, str) and 0 < len(prompt) <= 6000,
            "Supply a short dimensioned CAD description.",
        )
        if self.check_bore:
            evidence4.check_bore(prompt)
        proposals = []
        errors = []
        attempted = 0

        def reject(source, stage, exc):
            errors.append(dict(source=source, stage=stage, error=str(exc)))

        for reading, text in self.interpretations(prompt):
            for name, decode in self.decoders():
                try:
                    extra_candidate = decode(text)
                except ValueError as exc:
                    reject(name, "decode", exc)
                else:
                    if extra_candidate is not None:
                        attempted += 1
                        proposals.append(extra_candidate | dict(reading=reading))
            if not self.include_previous:
                continue
            try:
                remaining, spec, finish, trace = self.split_extensions(text)
                body, commands = gen.split(remaining)
                require(
                    not gen3.UNSUPPORTED.search(remaining),
                    "Clarify unsupported or negated operations.",
                )
                require(
                    not re.search(r"\bor\b", remaining, re.I),
                    "Which of the alternatives should be used? Specify one choice.",
                )
                require(
                    not re.search(
                        r"\b(?:rectangular (?:through |sketch )?(?:opening|cutout|window|cut)|(?:pattern|repeat|array) (?:feature|operation))\b",
                        remaining,
                        re.I,
                    ),
                    "Put a rectangular opening or pattern in its own final sentence.",
                )
            except ValueError as exc:
                reject(reading or "input", "input", exc)
                continue

            def collect(a, source):
                if self.guard and a.get("route") != "stock":
                    try:
                        evidence4.check(body, a)
                    except ValueError as exc:
                        reject(source, "explicit evidence", exc)
                        return
                try:
                    candidate = finish4.apply(features4.apply(deepcopy(a), spec), finish)
                    candidate.update(source=source, reading=reading)
                    if trace:
                        candidate["neural_operations"] = deepcopy(trace)
                    proposals.append(candidate)
                except ValueError as exc:
                    reject(source, "extension", exc)

            if "rectangle" in spec and not commands:
                try:
                    seed = features4.stock(body)
                except ValueError:
                    pass
                else:
                    attempted += 1
                    collect(seed, "explicit stock and sketch")
                    continue

            def try_path(model, source, operation_text, segments=None):
                nonlocal attempted
                attempted += 1
                try:
                    normalized, extra, selectors, relative = model.previous.prepare(operation_text)
                    require(not extra, "Separate operations from relationships.")
                    valid, failures = model.interpretations(
                        prompt, normalized, commands, selectors, relative
                    )
                    for route, reason in failures.items():
                        reject(source + "/" + route, "parse", reason)
                    # Preserve the established preference for earlier operations on a disagreement.
                    order = (
                        ["legacy", "generated"]
                        if len(valid) == 2
                        and gen2.signature(valid["legacy"]) != gen2.signature(valid["generated"])
                        else ["generated", "legacy"]
                    )
                    for route in order:
                        if route not in valid:
                            continue
                        a = valid[route]
                        if segments:
                            a["segments"] = segments
                        collect(a, source + "/" + route)
                except ValueError as exc:
                    reject(source, "parse", exc)

            try_path(self.previous, "original", body)
            normalized = gen3.normalize(body)
            try:
                paths = list(search4.partitions(self.learned.segment, normalized))
            except ValueError as exc:
                reject("segmentation", "parse", exc)
                paths = []
            # Explicit sentence boundaries are another hypothesis for the newer link models.
            literal = [s.strip() for s in gen.SENTENCE.split(normalized.rstrip("."))]
            if len(literal) > 1 and literal not in paths:
                paths.append(literal)
            for i, segments in enumerate(paths):
                try_path(self.learned, "partition " + str(i + 1), ". ".join(segments), segments)
        try:
            return self.select(proposals, attempted, errors, prompt)
        except ValueError as exc:
            raise ValueError(str(exc) + " " + hint(prompt, str(exc), self.adviser)) from exc


def load(*, segment_weights=None, intent_weights=None, guard=True, check_bore=True):
    return Parser(segment_weights, intent_weights, guard, check_bore)
