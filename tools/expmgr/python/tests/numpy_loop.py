"""
A training without torch, run by expmgr's `argv` adapter (tests/lifecycle.rs, `argv_adapter_runs_a_numpy_loop`): a
numpy loop that logs through the framework-free store and checkpoints into step directories, each complete once its
`COMMITTED` marker exists (like Orbax). On SIGTERM (the adapter's stop signal) it checkpoints and exits; `--resume-step`
continues from a checkpoint, `--check` only checks the config (the adapter's `validate`).

    python loop.py --config <config: JSON> [--resume-step N | --check]
"""

import argparse
import json
import os
import signal
import sys
import time

import numpy as np

# The loop needs no deep learning framework: importing one fails from here on (expmgr's store included)
for _name in ("torch", "lightning", "pytorch_lightning", "jax"):
    sys.modules[_name] = None  # type: ignore[assignment]

TARGET = np.array([1.0, -2.0])


def save(run_dir: str, step: int, weights: np.ndarray) -> None:
    directory = os.path.join(run_dir, "ckpt", f"step_{step}")
    os.makedirs(directory, exist_ok=True)
    np.save(os.path.join(directory, "weights.npy"), weights)
    open(os.path.join(directory, "COMMITTED"), "w", encoding="utf-8").close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-step", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    from expmgr.store import MetricsStore  # pylint: disable=import-outside-toplevel  # after the frameworks are blocked

    with open(args.config, encoding="utf-8") as fp:
        config = json.load(fp)
    if args.check:
        float(config["lr"])  # the error of an invalid one is the reason
        return 0
    run_dir = os.environ["EXPMGR_RUN_DIR"]
    store = MetricsStore(os.path.join(run_dir, "metrics.db"), flush_secs=0)
    stop = []
    signal.signal(signal.SIGTERM, lambda signum, _frame: stop.append(signum))
    if hasattr(signal, "SIGBREAK"):
        # Windows: every stop signal arrives as a console break
        signal.signal(signal.SIGBREAK, lambda signum, _frame: stop.append(signum))

    step, weights = 0, np.zeros(2)
    if args.resume_step is not None:
        step = args.resume_step
        weights = np.load(os.path.join(run_dir, "ckpt", f"step_{step}", "weights.npy"))
        store.truncate_after(step)
        store.add_event("resume", step)
    while step < config["steps"] and not stop:
        weights -= config["lr"] * (weights - TARGET)
        step += 1
        store.add_scalars({"loss": float(((weights - TARGET) ** 2).sum())}, step)
        if step % config["every"] == 0:
            save(run_dir, step, weights)
        time.sleep(config["sleep"])
    if stop:
        save(run_dir, step, weights)
        store.add_event("stopped", step, data={"signal": stop[0]})
    store.flush()
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
