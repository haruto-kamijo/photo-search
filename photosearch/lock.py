"""Cross-platform locks for writers and short index publication windows."""

from contextlib import contextmanager
import errno
import os

from photosearch.paths import require_unlinked


@contextmanager
def file_lock(path, shared=False, *, blocking=True, readonly=False):
    with require_unlinked(path).open("rb" if readonly else "a+b") as stream:
        if os.name == "nt":
            import msvcrt
            import time

            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    if not blocking:
                        yield False
                        return
                    time.sleep(0.05)
        else:
            import fcntl

            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            try:
                fcntl.flock(stream, mode if blocking else mode | fcntl.LOCK_NB)
            except BlockingIOError:
                if blocking:
                    raise
                yield False
                return
        yield True
