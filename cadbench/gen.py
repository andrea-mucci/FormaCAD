"""FormaCAD Gen-1. Generate typed relationships, then validate the editable graph."""

import math
import re
from . import axis_check, context, frame
from .dimension_links import FIELDS
from .gen_data import ORDINAL
from .hybrid_native import require
from .unified_geometry import compile_graph, expand_parameters

# Segment the operation description from trailing relationship sentences.
SENTENCE = re.compile(r"[;]|\.(?!\d)")
FEATURE_ID = re.compile(r"\b(?:feature|operation)\s*(?:number\s*)?#?\s*\d+\b", re.I)
ORDINAL_ID = re.compile(
    rf"\b(?:{'|'.join(ORDINAL)}|\d+(?:st|nd|rd|th))\s+(?:feature|operation)\b", re.I
)
MEASURE = re.compile(r"\d\s*(?:mm|cm|in\b|deg|°)", re.I)
ATTACH = re.compile(
    r"\b(on top of|on|in|attach to|use)\s+([a-z][a-z '-]*?)(?=\s*(?:as support\b|[,.;]|$))", re.I
)
PLAIN = re.compile(
    r"(?:(?:the|a) )?(?:(?:first|second|third|fourth|previous|round|plain) )?boss$", re.I
)
NEGATIVE = re.compile(
    r"\b(?:not|never|except|without|either|or|unless|possibly|maybe|neither|instead)\b", re.I
)


def split(prompt):
    require(
        isinstance(prompt, str) and 0 < len(prompt) <= 6000,
        "Give a plate, features and optional dimension relationships.",
    )
    parts = SENTENCE.split(prompt.strip().removesuffix("."))
    require(all(s.strip() for s in parts), "Empty design sentence.")
    start = len(parts)
    for i, s in enumerate(parts):
        if FEATURE_ID.search(s) or (ORDINAL_ID.search(s) and len(MEASURE.findall(s)) < 2):
            start = i
            break
    require(len(parts) - start <= 32, "Use at most 32 dimension relationships.")
    return (prompt if start == len(parts) else ". ".join(s.strip() for s in parts[:start])), [
        s.strip() for s in parts[start:]
    ]


def apply_links(a, links):
    """Validate each generated statement against operation order, units and nominal values."""
    r = a["request"]
    fs = r["features"]
    p = r["parameters"]
    nominal = expand_parameters(r)
    last = 0
    for link in links:
        i, field, source, key = (link[k] for k in ("target", "field", "source", "source_field"))
        require(
            type(i) is int and 1 <= i <= len(fs) and i >= last,
            "List existing target features in order.",
        )
        last = i
        f = fs[i - 1]
        require(field in FIELDS and field in f, "Unknown target dimension.")
        old = f[field]
        require(
            old == f"f{i}_{field}" and old in p,
            "Give the target an independent nominal measurement.",
        )
        if source == "plate":
            require(key in ("width", "depth", "thickness"), "Unknown plate dimension.")
            name = key
        else:
            j = f.get("parent") if source == "parent" else source
            require(
                type(j) is int and 1 <= j < i,
                "The source must be an earlier feature or the attached parent.",
            )
            origin = fs[j - 1]
            require(key in FIELDS and key in origin, "Unknown source dimension.")
            name = origin[key]
        require(
            name in nominal and (field in ("angle", "tilt")) == (key in ("angle", "tilt")),
            "Use named dimensions with compatible units.",
        )
        scale, offset = link["scale"], link["offset"]
        require(
            all(type(v) in (int, float) and math.isfinite(v) for v in (scale, offset))
            and scale != 0,
            "Invalid formula coefficients.",
        )
        require(
            not offset or field not in ("angle", "tilt"),
            "Only length offsets are supported in text.",
        )
        require(
            math.isclose(nominal[old], scale * nominal[name] + offset, rel_tol=1e-10, abs_tol=1e-9),
            f"The generated relationship for {old} disagrees with its nominal measurement.",
        )
        del p[old]
        if scale == 1 and offset == 0:
            for other in fs:
                for k in FIELDS.intersection(other):
                    if other[k] == old:
                        other[k] = name
            for b in a["bindings"]:
                if b["parameter"] == old:
                    b["parameter"] = name
            formula = name
        else:
            r.setdefault("relations", {})[old] = dict(source=name, scale=scale, offset=offset)
            formula = f"{scale:g} × {name} {offset:+g}"
        link.update(parameter=name, formula=formula)
        a["questions"].append(f"Should {old} follow {formula} after edits?")
    compile_graph(r)


class Parser:
    def __init__(self, translator, *, frozen=False):
        self.frozen = frozen
        self.translator = translator
        self.local = axis_check.Checked(frame.CONTROL)
        self.design = context.load(symbolic=True)

    def prepare(self, prompt):
        body, commands = split(prompt)
        generated = []

        def translate(text, kind):
            require(not NEGATIVE.search(text), "Clarify the requested comparison or relationship.")
            output = dict(self.translator.translate(text, kind), text=text, kind=kind)
            generated.append(output)
            return output

        def replace(m):
            text = m[2].strip()
            if not re.search(r"\b(?:boss|post|pad|protrusion)\b", text, re.I) or PLAIN.fullmatch(
                text
            ):
                return m[0]
            # The existing parser already understands literal selectors.
            # Preserve explicit instructions and generate only unfamiliar phrases.
            phrase = re.sub(r"^(the|a) ", "", " ".join(text.lower().split()))
            if not self.frozen:
                # A placement followed by a construction verb introduces a new
                # feature. A literal boss reference may name its top surface.
                if re.search(
                    r"\b(?:add|create|raise|build|place|put|make)\s+(?:an?\s+)?(?:round |cylindrical |plain )?boss$",
                    phrase,
                ):
                    return m[0]
                phrase = re.sub(r"(?<=boss) (?:top|top face|top surface)$", "", phrase)
            if phrase in {name + " boss" for name in context.REL}:
                return m[0]
            label = translate(text, "selector")["selector"]
            require(label in context.REL, "Unknown generated selector.")
            return m[1] + " the " + label + " boss"

        normalized = ATTACH.sub(replace, body)
        require(
            not re.search(r"\b(?:not|never|except|without|either|unless|neither)\b", body, re.I)
            or not generated,
            "Clarify the attachment instruction.",
        )
        relative = bool(generated) or bool(
            set(re.findall("[a-z]+", normalized.lower())) & set(context.REL)
        )
        return normalized, commands, generated, relative

    def inspect(self, prompt):
        normalized, commands, generated, relative = self.prepare(prompt)
        a = (self.design if relative else self.local).inspect(normalized)
        for item in generated:
            a["questions"].append(f"Does ‘{item['text']}’ mean the {item['selector']} boss?")
        if commands:
            links = []
            for s in commands:
                require(not NEGATIVE.search(s), "Clarify the requested comparison or relationship.")
                links.append(dict(self.translator.translate(s, "link"), text=s, kind="link"))
            generated.extend(links)
            apply_links(a, links)
        return a | dict(
            mode="gen",
            prompt=prompt,
            operation_prompt=normalized,
            generated=generated,
            route="ranked" if relative else "local",
        )


def load(*, frozen=False):
    from . import gen_model

    return Parser(gen_model.load(), frozen=frozen)
