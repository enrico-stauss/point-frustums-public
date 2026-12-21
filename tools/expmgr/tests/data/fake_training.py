"""
The training of the ssh-host executor's tests (tests/ssh_host.rs), run by the `argv` adapter on a "host" reached over
the `Local` transport: it logs a loss per step into the run's store (expmgr's own, from the server's Python package
copied to the host), writes `ckpt/step=N.ckpt` every `every` steps and exits 0 after `steps`. It prints where it runs
and the text of the file `probe` names (a path of the server's repository in its config). `ignore` lists signals it
survives (a hung teardown); FAKE_RESUME names the checkpoint it continues from. With `rolling` it overwrites
`ckpt/rolling.ckpt` at every step; it writes one TensorBoard event file, `tb/events.out.tfevents.fake`.

    python fake_training.py <config: JSON>
"""

import json
import os
import signal
import sys
import time

from expmgr.store import MetricsStore


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as fp:
        config = json.load(fp)
    for name in config.get("ignore", []):
        signal.signal(getattr(signal, name), lambda signum, _frame: print(f"ignored {signum}", flush=True))
    run = os.environ["EXPMGR_RUN_DIR"]
    print(f"run dir {run}", flush=True)
    with open(config["probe"], encoding="utf-8") as fp:
        print(f"probe {fp.read().strip()}", flush=True)
    store = MetricsStore(os.path.join(run, "metrics.db"), flush_secs=0)
    step = 0
    resume = os.environ.get("FAKE_RESUME")
    if resume:
        with open(resume, encoding="utf-8") as fp:
            step = int(fp.read())
        print(f"resumed from {resume}", flush=True)
    for sub in ("ckpt", "tb"):
        os.makedirs(os.path.join(run, sub), exist_ok=True)
    with open(os.path.join(run, "tb", "events.out.tfevents.fake"), "w", encoding="utf-8") as fp:
        fp.write("tb")
    while step < config["steps"]:
        step += 1
        store.add_scalars({"loss": 1.0 / step}, step)
        if config.get("rolling"):
            with open(os.path.join(run, "ckpt", "rolling.ckpt"), "w", encoding="utf-8") as fp:
                fp.write(str(step))
        if step % config["every"] == 0:
            with open(os.path.join(run, "ckpt", f"step={step}.ckpt"), "w", encoding="utf-8") as fp:
                fp.write(str(step))
        time.sleep(config["sleep"])
    store.close()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
