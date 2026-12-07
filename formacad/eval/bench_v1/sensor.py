"""Compatibility import for the unchanged frozen observation model."""

import sys

from formacad.data import sensor

sys.modules[__name__] = sensor
