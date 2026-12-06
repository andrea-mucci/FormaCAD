import importlib.metadata as meta
import os
import platform
import sys
import resource
import shutil
import subprocess
from pathlib import Path


def info():
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    return dict(
        python=sys.version.split()[0],
        system=platform.system(),
        machine=platform.machine(),
        cpu=cpu,
        logical_cpus=os.cpu_count(),
        ram_gib=round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 2),
        versions={
            k: meta.version(k) for k in ("cadquery", "cadquery-ocp", "torch") if installed(k)
        },
    )


def installed(k):
    try:
        meta.version(k)
        return True
    except meta.PackageNotFoundError:
        return False


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


if __name__ == "__main__":
    import json
    import torch

    data = info()
    data.update(
        cuda=torch.cuda.is_available(),
        devices=[torch.cuda.get_device_name(n) for n in range(torch.cuda.device_count())],
        free_disk_gib=round(shutil.disk_usage(".").free / 2**30, 1),
    )
    probe = subprocess.run(
        [
            "scripts/freecad-python",
            "-c",
            "import FreeCAD, Part; print(FreeCAD.Version()[:3], Part.OCC_VERSION)",
        ],
        capture_output=True,
        text=True,
    )
    data["freecad"] = probe.stdout.strip() if not probe.returncode else probe.stderr[-500:]
    print(json.dumps(data, indent=2))
    sys.exit(probe.returncode)
