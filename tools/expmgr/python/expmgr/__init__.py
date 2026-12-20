"""Python side of expmgr: the metrics store, the Lightning logger and callback, the launcher, the TensorBoard importer
and the on-demand point cloud renderer. Loaded via PYTHONPATH by the expmgr server, independent of the experiment's
branch."""

import signal


def interrupt_on_break() -> None:
    """On Windows a stop arrives as a console break (expmgr's executor cannot send SIGINT there), which Python sees as
    SIGBREAK and by default dies of: raise KeyboardInterrupt instead, so the training shuts down as after Ctrl+C. A no-op
    elsewhere."""
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
