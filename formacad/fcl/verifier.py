"""One supervised verifier with owner-scoped claims and auditable live dependency paths."""

from fractions import Fraction

from . import assertions
from .decision import FAIL
from .intent import PROPERTIES, project
from .obligations import Issue
from .review import hold
from .scope import ScopedReader
from .spec import TERM, Design, require


def effects(graph):
    """Trace an operation's source field through *value* dependencies, not build order."""
    args = {
        k: (op["target"], arg) for op in graph["operations"] for k, arg in op["arguments"].items()
    }
    rows = []
    for field, (target, a) in args.items():
        path = [field]
        scale = Fraction(1)
        offset = Fraction(0)
        while args[path[-1]][1]["input"]:
            item = args[path[-1]][1]
            parent = item["input"]
            require(parent not in path and parent in args)
            term = TERM.fullmatch(item["expression"])
            require(term and term[1] == parent)
            if term[2]:
                n = Fraction(term[3])
                if term[2] in ("+", "-"):
                    offset += scale * (n if term[2] == "+" else -n)
                else:
                    scale *= n if term[2] == "*" else 1 / n
            path.append(parent)
        if len(path) == 1:
            continue
        root = args[path[-1]][1]
        rows.append(
            dict(
                field=field,
                owner=a["owner"],
                operation=target,
                driver=path[-1],
                driver_owner=root["owner"],
                path=path,
                scale=str(scale),
                offset_mm=str(offset),
                pending=root["pending"],
                sources=[args[k][1]["sentence"] for k in path],
            )
        )
    return rows


def certify(out, parsed):
    graph = out["coverage"]
    original, parts, bindings = parsed
    require(
        all(
            (e := out["evidence"].get(k)) and (e["binding"], e["sentence"]) == v
            for k, v in bindings.items()
        )
    )
    obligations = []
    for p, clause in zip(original, parts, strict=True):
        row = graph["sentences"][p.index - 1]
        require(row["quote"] == p.quote)
        for key, value in clause.requirements:
            require(PROPERTIES[graph["family"]][key] == value)
            obligations.append(dict(property=key, value=value, sentence=p.index))
        for c in clause.claims:
            ev = out["evidence"][c.field]
            if c.basis in ("radius", "per side"):
                require(ev["basis"] == c.basis)
            ev["typed_basis"] = c.basis
    for e in out["evidence"].values():
        if "offset" in e and e["sentence"] <= len(original):
            s = original[e["sentence"] - 1]
            require(e["absolute"] == s.start + e["offset"])
            if "literal" in e:
                require(s.quote[e["offset"] :].lower().startswith(e["literal"]))
    relations = effects(graph)
    if out["status"] == "advisory":
        values = Design.parse(out["line"]).resolve()
        for edge in relations:
            require(
                values[edge["field"]]
                == values[edge["driver"]] * Fraction(edge["scale"]) + Fraction(edge["offset_mm"])
            )
    graph["source_requirements"] = obligations
    graph["edit_effects"] = relations
    graph["typed_fields"] = list(bindings)
    return out


class Semantic(ScopedReader):
    """Require the final operation receipt to agree with the original typed claims."""

    def _checked(self, out, original):
        if out["status"] == "hold":
            return out
        try:
            text, _ = assertions.split(original)
            parsed = project(out["coverage"]["family"], text)
            return certify(out, parsed)
        except Issue as e:
            self.pending = None
            return dict(hold(e.category), unresolved=dict(index=e.sentence, quote=e.quote))
        except FAIL:
            self.pending = None
            return hold("unproved operation or direction")

    def start(self, text, inventories, reviews, revision="new"):
        return self._checked(super().start(text, inventories, reviews, revision), text)

    def answer(self, key, reply, inventories, reviews, revision="new"):
        prior = self.pending
        result = super().answer(key, reply, inventories, reviews, revision)
        return self._checked(result, prior.text) if prior else result
