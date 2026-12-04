"""Bind explicitly named dimensions across nonadjacent operations."""

from copy import deepcopy
from functools import wraps
import re

from .hybrid_native import require
from .unified_geometry import compile_graph, SIZES

# Only trailing whole sentences opt into this controlled grammar.
START = re.compile(r"(?:^|[.;])\s*link\s+feature\b", re.I)
RULE = re.compile(
    r"link\s+feature\s+([1-9]\d?)\s+([a-z]+)\s+to\s+"
    r"(?:feature\s+([1-9]\d?)|(plate|parent))\s+([a-z]+)",
    re.I,
)
FIELDS = {"x", "y", "recess"}.union(*SIZES.values())


def bind(proposal, rules):
    """Merge entire parameter groups in written order, preserving all downstream aliases."""
    out = deepcopy(proposal)
    request = out["request"]
    p, features = request["parameters"], request["features"]
    require(not request.get("edits"), "Link dimensions before specifying edits.")
    links = []
    last = 0
    for rule in rules:
        match = RULE.fullmatch(rule.strip().lower())
        require(match, "Use 'Link feature 4 diameter to feature 1 diameter' as a final sentence.")
        i, field, j, special, source = match.groups()
        i = int(i)
        require(i >= last, "List dimension links in target feature order.")
        last = i
        require(1 <= i <= len(features), "Missing target feature.")
        target = features[i - 1]
        require(field in FIELDS and field in target, "Missing target dimension.")
        if special == "plate":
            require(source in ("width", "depth", "thickness"), "Missing plate dimension.")
            name = source
        else:
            j = target.get("parent", 0) if special == "parent" else int(j)
            require(1 <= j < i, "Link to an earlier feature or the attached parent.")
            origin = features[j - 1]
            require(source in FIELDS and source in origin, "Missing source dimension.")
            name = origin[source]
        old = target[field]
        require(
            old == f"f{i}_{field}" and old in p, "Target must have its own explicit measurement."
        )
        require(
            name in p and (field in ("angle", "tilt")) == (source in ("angle", "tilt")),
            "Link two named dimensions with compatible units.",
        )
        require(p[old] == p[name], "Linked measurements must agree before linking.")
        for feature in features:
            for k in FIELDS.intersection(feature):
                if feature[k] == old:
                    feature[k] = name
        for b in out["bindings"]:
            if b["parameter"] == old:
                b["parameter"] = name
        del p[old]
        links.append(dict(instruction=rule.strip(), target=old, parameter=name))
        out["questions"].append(f"Should {name} drive {old} and all its existing uses?")
    compile_graph(request)
    out["dimension_links"] = links
    return out


def with_links(inspect):
    @wraps(inspect)
    def wrapped(self, prompt, *args, **kwargs):
        match = START.search(prompt) if isinstance(prompt, str) else None
        if match is None:
            return inspect(self, prompt, *args, **kwargs)
        require(len(prompt) <= 6000, "Shorten the design description.")
        rules = re.split(r"[.;]", prompt[match.start() :].strip().strip(".;"))
        require(1 <= len(rules) <= 32, "Use up to 32 dimension links.")
        result = bind(inspect(self, prompt[: match.start()].strip(), *args, **kwargs), rules)
        result["prompt"] = prompt
        return result

    return wrapped
