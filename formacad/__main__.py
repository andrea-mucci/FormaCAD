"""Review upright stock and explicit edits. Every export requires human review."""

import argparse
from importlib import import_module
import sys


# Only load the requested implementation. Never accept an arbitrary module name.
COMMANDS = {
    "design": ("design", "Generate a review draft from text or edit its linked dimensions"),
    "propose": ("propose", "Experimental learned operation draft from six views, for inspection only"),
    "height": ("end_height", "Measure upright height from two end planes and check side views"),
    "reconstruct": ("reconstruct", "Fit a family from six views and preview an editable change"),
    "draft": ("measured_draft", "Fit one centered axial cut using a supplied calibration"),
    "cuts": ("review_cuts", "Inspect candidate circular cuts using trusted local fits"),
    "plan": ("plan_views", "Allocate retakes across a batch with the upper-first rule"),
    "request": ("request_view", "Request a retake with a trusted local policy"),
    "measurements": ("measurement_template", "Prepare independent source measurement fields"),
    "edit": ("review_edit", "Preview a typed dimension change or confirm a reviewed export"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m formacad",
        description=__doc__,
        epilog="Use COMMAND --help for its inputs. Keep captures, weights and outputs private.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, add_help=False, help=description)
    args = list(sys.argv[1:] if argv is None else argv)
    command = parser.parse_args(args[:1]).command
    module = import_module("formacad.cli." + COMMANDS[command][0])
    module.main(args[1:])


if __name__ == "__main__":
    main()
