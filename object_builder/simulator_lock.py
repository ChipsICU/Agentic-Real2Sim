"""Serialize this user's Object Builder Kit workers on the shared GPU."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os
import tempfile


@contextmanager
def simulator_lock():
    path=Path(tempfile.gettempdir())/f'object-builder-kit-{os.getuid()}.lock'
    with path.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield
