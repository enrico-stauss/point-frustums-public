"""
A training without a deep learning framework, run by expmgr's `argv` adapter (tests/conformance.rs and others,
NUMPY_MANIFEST in tests/common/mod.rs): a numpy loop recorded by `expmgr.run`, with step directories as checkpoints,
each complete once its `COMMITTED` marker exists (like Orbax). It has no epochs. When asked to stop it checkpoints and
exits; `--check` only checks the config (the adapter's `validate`).

    python loop.py --config <config: JSON> [--resume-step N] [--check]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# The loop needs no deep learning framework: importing one fails from here on (expmgr included)
for _name in ("torch", "lightning", "pytorch_lightning", "jax"):
    sys.modules[_name] = None  # type: ignore[assignment]


def save(run_dir: str, step: int, weights: np.ndarray) -> None:
    directory = os.path.join(run_dir, "ckpt", f"step_{step}")
    os.makedirs(directory, exist_ok=True)
    np.save(os.path.join(directory, "weights.npy"), weights)
    open(os.path.join(directory, "COMMITTED"), "w", encoding="utf-8").close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    # After the frameworks are blocked
    import expmgr  # pylint: disable=import-outside-toplevel
    from expmgr.rundata import files_fingerprint  # pylint: disable=import-outside-toplevel

    with open(args.config, encoding="utf-8") as fp:
        config = json.load(fp)
    if args.check:
        float(config["lr"])  # the error of an invalid one is the reason
        return 0
    run_dir = os.environ["EXPMGR_RUN_DIR"]
    with expmgr.run(total_steps=config["steps"]) as run:
        run.datasets([{"id": "toy/files", "splits": {"train": files_fingerprint(".", ["train.txt"])}}])
        target = np.loadtxt("train.txt")
        step, weights = args.resume_step, np.zeros_like(target)
        if run.resume:
            weights = np.load(os.path.join(run.resume, "weights.npy"))
            run.resumed(step)
        while step < config["steps"] and not run.should_stop:
            if step == config.get("fail_at_step"):
                raise RuntimeError("toy failure")
            weights -= config["lr"] * (weights - target)
            step += 1
            run.log({"loss": ((weights - target) ** 2).sum()}, step)
            if step % config["every"] == 0:
                save(run_dir, step, weights)
            time.sleep(config["sleep"])
        if run.should_stop and config.get("save_on_stop", True):
            save(run_dir, step, weights)
    return 0


if __name__ == "__main__":
    sys.exit(main())
