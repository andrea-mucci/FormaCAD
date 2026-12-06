"""Compatibility entry point for formacad.data.shared_feedback_examples."""
import sys

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    runpy.run_module("formacad.data.shared_feedback_examples", run_name="__main__", alter_sys=True)
else:
    from importlib import import_module

    sys.modules[__name__] = import_module("formacad.data.shared_feedback_examples")
