"""Generate a complete operation program and bind checked dimension relationships."""

from copy import deepcopy
from . import constraints2, gen, gen_model, links2, wording2
from .hybrid_native import require
from .unified_geometry import compile_graph


def signature(a):
    return a["request"], [v["parameter"] for v in a["bindings"]]


class Parser:
    def __init__(self, operations, strict):
        self.operations = operations
        self.strict = strict
        self.previous = gen.load()
        self.links = gen_model.load(links2.WEIGHTS)

    def linear(self, text, proposal):
        link = constraints2.parse(text)
        if link is not None:
            link["method"] = "linear grammar"
            constraints2.apply(proposal, link)
        return link

    def translators(self):
        return [("links2", self.links), ("gen1", self.previous.translator)]

    def finish(self, base, prompt, normalized, selectors, commands, route):
        a = deepcopy(base)
        generated = deepcopy(selectors)
        for item in selectors:
            a["questions"].append(f"Does ‘{item['text']}’ mean the {item['selector']} boss?")
        last = 0
        for text in commands:
            require(not gen.NEGATIVE.search(text), "Clarify the requested dimension relationship.")
            link = self.linear(text, a)
            if link is None:
                # Use a fresh graph for each attempt. A rejected formula may
                # already have merged parameters before a geometry guard fails.
                errors = []
                for method, model in self.translators():
                    try:
                        link = dict(
                            model.translate(text, "link"), text=text, kind="link", method=method
                        )
                        candidate = deepcopy(a)
                        gen.apply_links(candidate, [link])
                    except ValueError as exc:
                        errors.append(str(exc))
                        continue
                    a = candidate
                    break
                else:
                    raise ValueError(
                        "Could not bind the dimension. " + " ".join(dict.fromkeys(errors))
                    )
            require(link["target"] >= last, "List relationships in target feature order.")
            last = link["target"]
            generated.append(link)
        compile_graph(a["request"])
        return a | dict(
            mode="gen2-strict" if self.strict else "gen2",
            route=route,
            prompt=prompt,
            operation_prompt=normalized,
            generated=generated,
            review_required=True,
        )

    def inspect(self, prompt):
        normalized, commands, selectors, relative = self.previous.prepare(prompt)
        return self.prepared(prompt, normalized, commands, selectors, relative)

    def interpretations(self, prompt, normalized, commands, selectors, relative):
        expanded = wording2.normalize(normalized)
        routes = [("generated", self.operations)]
        if not self.strict:
            routes.append(("legacy", self.previous.design if relative else self.previous.local))
        valid = {}
        errors = {}
        for route, model in routes:
            try:
                used = expanded if route == "generated" else normalized
                try:
                    base = model.inspect(used)
                except ValueError:
                    if used == expanded:
                        raise
                    used = expanded
                    base = model.inspect(used)
                if used != normalized:
                    base["questions"].append(
                        "Check the expanded operation wording and dimension order. " + used
                    )
                valid[route] = self.finish(base, prompt, used, selectors, commands, route)
            except ValueError as exc:
                errors[route] = str(exc)
        return valid, errors

    def prepared(self, prompt, normalized, commands, selectors, relative):
        valid, errors = self.interpretations(prompt, normalized, commands, selectors, relative)
        require(valid, " ".join(dict.fromkeys(errors.values())))
        if len(valid) == 2 and signature(valid["generated"]) != signature(valid["legacy"]):
            a = valid["legacy"]
            a["alternative"] = dict(
                request=valid["generated"]["request"], program=valid["generated"].get("program")
            )
            a["questions"].append(
                "The generated and earlier operation parsers disagree. The earlier proposal is selected. Check every operation and measurement against the alternative."
            )
        else:
            a = valid.get("generated") or valid["legacy"]
        a["route_errors"] = errors
        if errors:
            a["warnings"].append(
                "Only one operation parser returned a valid proposal. Check the rejected interpretation in the prediction details."
            )
        return a


def replay(a):
    """Rebuild a generated request from typed records and links, without model weights."""
    from . import ops2

    require(a.get("route") == "generated", "Only generated operation programs can be replayed.")
    base = ops2.execute(a["program"], a["program_inputs"])
    base["questions"] = []
    last = 0
    for link in deepcopy(a["generated"]):
        if link["kind"] == "selector":
            continue
        require(link["target"] >= last, "Out-of-order dependency.")
        last = link["target"]
        if link["kind"] == "linear":
            constraints2.apply(base, link)
        else:
            require(link["kind"] == "link", "Unknown relationship record.")
            gen.apply_links(base, [link])
    compile_graph(base["request"])
    return base["request"]


def load(*, strict=False, prior_weight=1.0, decoder_weight=1.0):
    from . import ops2

    return Parser(ops2.load(prior_weight=prior_weight, decoder_weight=decoder_weight), strict)
