"""Combine long neural predictions, fully explicit readings and checked affine links."""

import math
import re

from . import affine, dialog10, gen11, language12, model12, search4, whole7
from .hybrid_native import require

ROUTES = (*gen11.ROUTES, "model12", "explicit12", "linked12")
LINK = re.compile(r"\.\s+then\s+(?=(?:link|tie)\b)", re.I)


def constrain(request, commands):
    """Turn independent nominal dimensions into live formulas without moving the design."""
    nominal = affine.expand_parameters(request)

    def resolve(phrase):
        choices = dialog10.options(request, phrase, None)
        require(len(choices) == 1, f"Specify one numbered feature and dimension for '{phrase}'.")
        return choices[0]

    require(0 < len(commands) <= 16, "Supply one to sixteen links.")
    for text in commands:
        command = dialog10.clean11(text)
        require(
            len(command) <= 512 and command.startswith(("link ", "tie ")), "Expected a short link."
        )
        updated, key = dialog10.draft(request, command, resolve)
        require(key in request["parameters"], "Each new link needs a different independent target.")
        values = affine.expand_parameters(updated)
        require(
            math.isclose(values[key], nominal[key], rel_tol=0, abs_tol=1e-8),
            f"The link gives {key} = {values[key]:g} mm, conflicting with {nominal[key]:g} mm.",
        )
        request = updated
    final = affine.expand_parameters(request)
    require(
        all(math.isclose(final[k], v, rel_tol=0, abs_tol=1e-8) for k, v in nominal.items()),
        "The linked dimensions change the supplied nominal design.",
    )
    return request


def replay(a):
    if a["route"] == "linked12":
        t = a["trace"]
        return constrain(replay(t["base"]), t["links"])
    if a["route"] == "explicit12":
        return whole7.lower(a["trace"], max_features=language12.LIMIT)["request"]
    if a["route"] == "model13":
        from . import model13

        return model13.replay(a)
    if a["route"] == "model12":
        return model12.replay(a)
    return gen11.replay(a)


def neural(text, path, label):
    if not model12.eligible(text):
        return None
    a = model12.predict(text, path)
    a["trace"].update(interpreted_text=text, checkpoint_role=label)
    a["source"] += " (" + label + ")"
    a["warnings"].append("Review the order, units and sources of shared dimensions.")
    return a


def explicit(text):
    if not re.search(r"\b(?:plate|slab)\b", text, re.I):
        return None
    try:
        return language12.parse(text)
    except ValueError:
        return None


class Parser(gen11.Parser):
    whole_routes = (*gen11.Parser.whole_routes, "model12", "explicit12")

    def __init__(self, *, long_weights=model12.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.new_weights = long_weights

    def decoders(self):
        readers = [("Gen-12 reader", lambda t: neural(t, self.new_weights, "selected checkpoint"))]
        if self.include_previous:
            if self.new_weights != model12.SMALL:
                readers.append(
                    (
                        "compact Gen-12 reader",
                        lambda t: neural(t, model12.SMALL, "compact checkpoint"),
                    )
                )
            readers.extend([*super().decoders(), ("explicit prose", explicit)])
        return readers

    def select(self, proposals, attempted, errors, prompt):
        # A fully consumed explicit interpretation also constrains invalid solids.
        # A conflicting neural guess cannot silently rescue an impossible layout.
        full = {a["reading"]: a for a in proposals if a["route"] == "explicit12"}
        keep = []
        for a in proposals:
            parsed = full.get(a["reading"])
            if parsed and a["request"] != parsed["request"]:
                errors.append(
                    dict(
                        source=a["source"],
                        stage="phrase check",
                        error="Conflicts with explicit fields.",
                    )
                )
                continue
            if parsed and a["route"] == "model12":
                a["trace"]["checked_phrases"] = parsed["trace"]["phrases"]
            keep.append(a)
        return super().select(keep, attempted, errors, prompt)

    def inspect(self, prompt):
        require(
            isinstance(prompt, str) and 0 < len(prompt) <= 6000,
            "Supply a short dimensioned request.",
        )
        body, *links = LINK.split(prompt)
        if links:
            require(self.include_previous, "Use combined mode for explicit formulas.")
            body += "."
        result = super().inspect(body)
        # Normalization is allowed to retry a failed reading. Never let it
        # override an explicit graph whose original solid was impossible.
        original = explicit(body) if self.include_previous else None
        if original:
            require(
                all(a["request"] == original["request"] for a in [result, *result["candidates"]]),
                "The proposed geometry conflicts with the original dimensions.",
            )
        if links:
            require(
                len(result["candidates"]) == 1 and not result["clarification"],
                "Resolve the base design before adding formulas.",
            )
            require(
                result["route"]
                in (
                    "model11",
                    "model12",
                    "model13",
                    "explicit12",
                    "model10",
                    "model9",
                    "model8",
                    "whole7",
                    "explicit7",
                ),
                "Start with a supported whole plate program before adding formulas.",
            )
            q = constrain(result["request"], links)
            trace = dict(
                base={k: result[k] for k in ("route", "trace", "source", "request")}, links=links
            )
            linked = dict(
                route="linked12",
                source=result["source"] + " with explicit formulas",
                trace=trace,
                request=q,
                reading=None,
                bindings=[b for b in result["bindings"] if b["parameter"] in q["parameters"]],
                questions=result["questions"],
                warnings=[
                    *result["warnings"],
                    "Verify the live formulas as well as nominal sizes.",
                ],
            )
            result = search4.select([linked], 1, [], prompt)
        for a in [result, *result["candidates"]]:
            # Legacy readers also support drilling through a boss and circular
            # openings. Apply long-program consistency rules only in their domain.
            if a["route"] in ("model11", "model12", "explicit12", "linked12"):
                language12.check_intent(prompt)
            a["mode"] = "gen12" if self.include_previous else "gen12-whole"
            if a["route"] in ("model12", "explicit12", "linked12"):
                require(replay(a) == a["request"], "Gen-12 replay mismatch.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
