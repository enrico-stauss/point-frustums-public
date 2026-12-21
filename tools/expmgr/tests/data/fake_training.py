"""
The training of the ssh-host executor's tests (tests/ssh_host.rs), run by the `argv` adapter on a "host" reached over
the `Local` transport: it logs a loss per step into the run's store (expmgr's own, from the server's Python package
copied to the host), writes `ckpt/step=N.ckpt` every `every` steps and exits 0 after `steps`. It prints where it runs
and the text of the file `probe` names (a path of the server's repository in its config). `ignore` lists signals it
survives (a hung teardown); FAKE_RESUME names the checkpoint it continues from. With `rolling` it overwrites
`ckpt/rolling.ckpt` at every step; it writes one TensorBoard event file, `tb/events.out.tfevents.fake`.

A config of `key: value` lines (YAML's flat form, each value JSON or a plain string) stands for a stream's: the fake
prints its `cache_dir` and `cache_size` and how many chunks the cache had, writes a chunk
(`stream/chunk-N.bin`, with the `.lock` file litdata leaves) with each checkpoint, and, under an AWS profile (tests/colab.rs), runs the profile's
`credential_process` and prints the expiry of what it got (never the keys).

    python fake_training.py <config: JSON, or key: value lines>
"""

import configparser
import json
import os
import shlex
import signal
import subprocess
import sys
import time

from expmgr.store import MetricsStore


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fp:
        text = fp.read()
    try:
        return json.loads(text)
    except ValueError:
        config = {}
        for line in text.splitlines():
            key, _, value = line.partition(":")
            try:
                config[key.strip()] = json.loads(value)
            except ValueError:
                config[key.strip()] = value.strip()
        return config


def credentials() -> None:
    """The profile's credential_process, as botocore runs it: the expiry it gives, and whether it has a session"""
    parser = configparser.ConfigParser()
    parser.read(os.environ["AWS_CONFIG_FILE"])
    section = parser["profile " + os.environ["AWS_PROFILE"]]
    answer = json.loads(
        subprocess.run(shlex.split(section["credential_process"]), capture_output=True, check=True).stdout
    )
    print(
        f"credentials until {answer['Expiration']} session {bool(answer['SessionToken'])} at {section['endpoint_url']}",
        flush=True,
    )


def main() -> int:
    config = load(sys.argv[1])
    chunks = None
    if "cache_dir" in config:
        print(f"stream cache {config['cache_dir']} size {config.get('cache_size')}", flush=True)
    if config.get("cache_dir"):
        chunks = os.path.join(config["cache_dir"], "stream")
        os.makedirs(chunks, exist_ok=True)
        print(f"cache had {sum(n.endswith('.bin') for n in os.listdir(chunks))} chunks", flush=True)
    if os.environ.get("AWS_PROFILE"):
        credentials()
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
            if chunks:
                for name in (f"chunk-{step}.bin", f"chunk-{step}.bin.lock"):
                    with open(os.path.join(chunks, name), "w", encoding="utf-8") as fp:
                        fp.write(str(step))
        time.sleep(config["sleep"])
    store.close()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
