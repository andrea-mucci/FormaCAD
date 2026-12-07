"""Inference dependencies. Resolve historical imports from the read-only replay sources."""

from formacad._compat import replay_path

__path__.append(replay_path(__name__))
