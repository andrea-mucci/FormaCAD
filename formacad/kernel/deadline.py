"""Hard deadlines for native work in single-threaded Linux CPU workers.

Only trusted in-process functions and their results cross the anonymous IPC pipe.
Never pass a file, socket or user-provided serialized payload to the receiver.
Fork before initializing any CUDA context or starting background threads.
"""

import ctypes
import math
from multiprocessing import Pipe
import os
import signal
import time

from formacad.data.private_io import disable_crash_dumps


def bounded(seconds, function, *args, **kwargs):
    """Run one isolated transaction, including all its native calls, or fail closed."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("positive finite deadline required")
    deadline = time.monotonic() + seconds
    parent = os.getpid()
    read, write = Pipe(duplex=False)
    pid = os.fork()
    if not pid:
        try:
            read.close()
            disable_crash_dumps()
            # Nested fits must die if the outer case times out. Check the race
            # between fork and installation of Linux PR_SET_PDEATHSIG.
            if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
                os._exit(2)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, max(deadline - time.monotonic(), 1e-6))
            write.send(function(*args, **kwargs))
            os._exit(0)
        except BaseException:
            os._exit(1)
    write.close()
    try:
        if not read.poll(max(0, deadline - time.monotonic())):
            raise TimeoutError("native deadline")
        try:
            result = read.recv()
        except (EOFError, OSError):
            if time.monotonic() >= deadline:
                raise TimeoutError("native deadline") from None
            raise RuntimeError("native transaction failed") from None
        if time.monotonic() > deadline:
            raise TimeoutError("native deadline")
        return result
    finally:
        read.close()
        # The child has no cleanup duties after sending. It stays waitable
        # until reaped, so its PID cannot be reassigned before this kill.
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
