"""Reapply all supplied drawing dimensions after a confirmed fluted channel edit."""

import argparse
import os
from pathlib import Path

from .dimensions40 import revise


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--confirm-through", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(revise(a.folder, a.confirm_through, a.output)["signed_errors_mm"])
