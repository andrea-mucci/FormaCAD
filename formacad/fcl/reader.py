"""Deterministic source-only parsing before any model input."""

from . import composition, guarded
from .decision import FAIL


def source_only(text):
    try:
        return composition.interpret(text)
    except FAIL:
        return guarded.extended(text)
