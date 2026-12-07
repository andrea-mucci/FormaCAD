"""Read-only lookup for legacy module attribute chains."""


def legacy_attributes(namespace, aliases):
    def lookup(name):
        if name in aliases and aliases[name] in namespace:
            return namespace[aliases[name]]
        raise AttributeError(name)

    return lookup


def replay_path(package):
    """Resolve historical imports after the active package, preserving module names."""
    from pathlib import Path

    return str(Path(__file__).resolve().parents[1] / "archive" / package.rsplit(".", 1)[-1])
