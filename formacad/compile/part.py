"""Compile editable feature graphs to placed solid shapes."""

from .assembly import place
from .features import compile_parts


def build(doc):
    """Compile a fresh graph. No execution of embedded code or automatic approval."""
    return place(compile_parts(doc), doc["ports"], doc["assembly"])
