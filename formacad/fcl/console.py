"""Trusted offline replay of supplied channels. No storage, network or edit capability."""

from .spec import require


def unique(pairs):
    require(len(pairs) == len(dict(pairs)))
    return dict(pairs)


def channels(obj):
    require(
        type(obj) is dict
        and set(obj) in ({"14", "27", "12"}, {"27", "12"})
        and all(type(v) is str and len(v) <= 560 for v in obj.values())
    )
    return {int(n): v for n, v in obj.items()}
