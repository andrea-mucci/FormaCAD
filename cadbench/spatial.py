"""Dispatch closed, data-only recipes for paths, sections and attached workplanes."""

import ast

OPS = {"helix", "sections", "sweeps", "inclined", "fc_planes", "mixed"}


def module(op):
    if op == "mixed":
        from . import mixed

        return mixed
    if op == "helix":
        from . import helix

        return helix
    if op == "fc_planes":
        from . import fc_planes

        return fc_planes
    if op == "sections":
        from . import sections

        return sections
    if op == "sweeps":
        from . import sweeps

        return sweeps
    if op == "inclined":
        from . import inclined

        return inclined
    raise ValueError("unknown spatial recipe")


def native(op):
    if op == "mixed":
        from . import mixed_fc

        return mixed_fc
    if op == "helix":
        from . import helix_fc

        return helix_fc
    if op == "fc_planes":
        from . import fc_planes_fc

        return fc_planes_fc
    if op == "sections":
        from . import sections_fc

        return sections_fc
    if op == "sweeps":
        from . import sweeps_fc

        return sweeps_fc
    if op == "inclined":
        from . import inclined_fc

        return inclined_fc
    raise ValueError("unknown spatial recipe")


def extract(tree):
    methods = {
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    if "makeHelix" in methods:
        return module("helix").extract(tree)
    if "sweep" in methods:
        return module("sweeps").extract(tree)
    if methods & {"spline", "loft"}:
        return module("sections").extract(tree)
    if "transformed" in methods:
        return module("inclined").extract(tree)
    return None


def resolve(node, params):
    return module(node["op"]).resolve(node, params)


def build(node, params):
    return module(node["op"]).build(resolve(node, params))
