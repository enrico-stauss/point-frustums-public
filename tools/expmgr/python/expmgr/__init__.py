"""Python side of expmgr: `expmgr.run`, which records any training loop, the metrics store, the Lightning logger, callback
and launcher, the TensorBoard importer. Loaded via PYTHONPATH by the expmgr server, independent of the experiment's
branch."""

import signal

# No module may be named `run`: its import would replace this function
from .record import run

__all__ = ["interrupt_on_break", "run"]


def interrupt_on_break() -> None:
    """On Windows a stop arrives as a console break (expmgr's executor cannot send SIGINT there), which Python sees as
    SIGBREAK and by default dies of: raise KeyboardInterrupt instead, so the training shuts down as after Ctrl+C. A no-op
    elsewhere."""
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
