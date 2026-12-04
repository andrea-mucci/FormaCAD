"""Search multi-feature programs alongside earlier editable interpretations."""

from . import gen6, whole7
from .hybrid_native import require


ROUTES = ("whole7", "explicit7")


def replay(a):
    return whole7.replay(a) if a["route"] in ROUTES else gen6.replay(a)


def decode(text, weights, *, fallback):
    try:
        return whole7.predict(text, weights)
    except ValueError as exc:
        if not fallback:
            raise
        # The same evidence grammar can supply a complete explicit program.
        # Record the neural refusal so coverage is attributed to the correct route.
        try:
            trace = whole7.alignment(*whole7.tokens(text))
            proposal = whole7.lower(trace)
        except ValueError:
            raise exc from None
        trace["neural_refusal"] = str(exc)
        return proposal | dict(route="explicit7", source="explicit multi-feature dimensions")


class Parser(gen6.Parser):
    whole_routes = (*ROUTES, "whole6")

    def __init__(self, *, whole_weights=whole7.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.whole_weights = whole_weights

    def multi(self, text):
        return decode(text, self.whole_weights, fallback=self.include_previous)

    def decoders(self):
        previous = super().decoders() if self.include_previous else []
        return [("multi-feature program", self.multi), *previous]

    def select(self, proposals, attempted, errors, prompt):
        # When every field was explicitly accounted for, a legacy reading that
        # drops or rebinds one must not rescue an impossible solid. Keep separate
        # alternatives from the user's wording eligible for clarification.
        explicit = {a["reading"]: a["request"] for a in proposals if a["route"] in ROUTES}
        eligible = []
        for a in proposals:
            if a["reading"] in explicit and a["request"] != explicit[a["reading"]]:
                errors.append(
                    dict(
                        source=a["source"],
                        stage="explicit dimensions",
                        error="Different graph for a fully specified multi-feature reading.",
                    )
                )
            else:
                eligible.append(a)
        return super().select(eligible, attempted, errors, prompt)

    def inspect(self, prompt):
        a = super().inspect(prompt)
        for item in [a, *a["candidates"]]:
            item["mode"] = "gen7" if self.include_previous else "gen7-whole"
            if item["route"] in ROUTES:
                require(replay(item) == item["request"], "Multi-feature program failed replay.")
        return a


def load(**kwargs):
    return Parser(**kwargs)


def repair_prompt(prompt, allowed, folder, *, whole_weights=whole7.WEIGHTS):
    """Decode one explicit program before solid filtering, retaining its original trace."""
    import json
    from . import cad_request, repair7

    original = decode(prompt, whole_weights, fallback=True)
    require(replay(original) == original["request"], "Multi-feature program failed replay.")
    report = repair7.suggest(original["request"], allowed) | dict(
        prompt=prompt, original_route=original["route"], original_trace=original["trace"]
    )
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if report["status"] == "unresolved":
        return report
    warnings = []
    if report["status"] == "suggested":
        for key, change in report["changes"][0]["parameters"].items():
            warnings.append(
                f"Proposed change to {key} from {change['before']:g} to {change['after']:g} mm. Approve only if acceptable."
            )
    # The original bindings and trace describe the failed design. Keep them in
    # the report, separate from the proposed dimensions in the editable view.
    cad_request.review(
        dict(
            mode="gen7",
            prompt=prompt,
            route="repair candidate awaiting review",
            review_required=True,
            request=report.get("suggestion", report["original"]),
            warnings=warnings,
            questions=[],
            bindings=[],
            repair_report=report,
        ),
        folder / "review",
    )
    return report
