"""Read-only lookup for legacy module attribute chains."""


def legacy_attributes(namespace, aliases):
    def lookup(name):
        if name in aliases and aliases[name] in namespace:
            return namespace[aliases[name]]
        raise AttributeError(name)

    return lookup
