"""One heavy job at a time on the server.

Streamlit serves every visitor from the same Python process. If two people start a delineation or a report at the
same moment, both jobs need memory at once and the free server can run out. This lock makes the second job wait
(with a message) until the first one has finished."""
import threading
import time
from contextlib import contextmanager

HEAVY = threading.Lock()


@contextmanager
def heavy_job(wait_message=None):
    """with heavy_job(lambda: box.info('…')):  -- runs the job when no other heavy job is running."""
    got = HEAVY.acquire(blocking=False)
    if not got:
        if wait_message:
            wait_message()
        t0 = time.time()
        while not HEAVY.acquire(timeout=1.0):
            if time.time() - t0 > 900:          # never wait for ever: after 15 minutes, go ahead anyway
                break
        else:
            got = True
    try:
        yield
    finally:
        if got:
            HEAVY.release()


def heavy(fn):
    """Wrap a download-maker so it also waits its turn."""
    def run():
        with heavy_job():
            return fn()
    return run
