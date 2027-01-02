"""The templates of `expmgr init` (templates/) against the real libraries, launched by the commands of their expmgr.toml as
the server does it. What is not installed here is skipped: CI installs the rest in an environment of its own
(.github/workflows/ci.yml, Templates). The server's side is tests/init.rs."""

import contextlib
import fnmatch
import importlib.util
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import tomllib

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYLIB = os.path.dirname(HERE)
TEMPLATES = os.path.join(os.path.dirname(PYLIB), "templates")
TORCHRUN = ["{python}", "-P", "-m", "torch.distributed.run", "--standalone", "--local-addr=localhost",
            "--nproc-per-node=2", "train.py", "--config", "{config}"]  # fmt: skip
WINDOWS = os.name == "nt"
# GitHub's macOS runners take 2 minutes to connect two processes, where Linux takes seconds (test_ddp.py has it there)
NO_TORCHRUN = pytest.mark.skipif(
    WINDOWS or (sys.platform == "darwin" and "CI" in os.environ), reason="torchrun: Linux runs it"
)
GLOO = ("report_to: none", "report_to: none\n  ddp_backend: gloo")
# train.py, where only the second process gets the stop signal
ONE_IS_STOPPED = """import os, runpy, signal
from expmgr.record import Run
log = Run.log
def log_and_stop(run, values, step):
    log(run, values, step)
    if step == 60 and os.environ["RANK"] == "1" and not run.should_stop:
        signal.raise_signal(signal.SIGINT)
Run.log = log_and_stop
runpy.run_path("train.py", run_name="__main__")
"""


def needs(*modules: str):
    missing = [module for module in modules if importlib.util.find_spec(module) is None]
    return pytest.mark.skipif(bool(missing), reason=f"{', '.join(missing)} not installed")


class Project:
    """A template in a directory of its own, with one run"""

    def __init__(self, name: str, directory):
        self.directory, self.run_dir = str(directory / "code"), str(directory / "run")
        shutil.copytree(os.path.join(TEMPLATES, name), self.directory)
        os.makedirs(self.run_dir)
        with open(os.path.join(self.directory, "expmgr.toml"), "rb") as fp:
            self.manifest = tomllib.load(fp)
        self.config = os.path.join(self.directory, self.manifest["train"]["base_config"])

    def configure(self, *changes: tuple[str, str]) -> None:
        with open(self.config, encoding="utf-8") as fp:
            text = fp.read()
        for old, new in changes:
            assert text.count(old) == 1, f"{old} in {text}"
            text = text.replace(old, new)
        with open(self.config, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)

    def start(self, command: list[str] | None = None, resume: str | None = None) -> subprocess.Popen:
        command = command or self.manifest["adapter"]["train"]
        env = {key: value for key, value in os.environ.items() if not key.startswith("EXPMGR_") and key != "RANK"}
        env.update(EXPMGR_RUN_DIR=self.run_dir, EXPMGR_FLUSH_SECS="0.2", EXPMGR_HEARTBEAT_SECS="0.2", JAX_PLATFORMS="cpu",
                   CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONPATH=os.pathsep.join([self.directory, PYLIB]))  # fmt: skip
        if resume:
            env["EXPMGR_RESUME"] = resume
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
        with open(os.path.join(self.run_dir, "run.log"), "ab") as log:
            return subprocess.Popen([a.format(python=sys.executable, config=self.config) for a in command],
                                    cwd=self.directory, env=env, stdout=log, stderr=log, **group)  # fmt: skip

    def finish(self, process: subprocess.Popen, codes: tuple[int, ...] = (0,)) -> None:
        try:
            code = process.wait(120)
        except subprocess.TimeoutExpired:
            process.terminate()  # torchrun ends its workers, which wait for each other
            process.wait(60)
            code = "timed out"
        with open(os.path.join(self.run_dir, "run.log"), encoding="utf-8", errors="replace") as fp:
            assert code in codes, fp.read()[-5000:]

    def checkpoints(self) -> list[tuple[int, str]]:
        """The complete ones with their step, oldest first, by the rules of the manifest (src/adapter.rs)"""
        rule = self.manifest["adapter"]["checkpoints"]
        found = []
        for directory, directories, files in os.walk(self.run_dir):
            for name in fnmatch.filter(directories if rule.get("directory") else files, rule["pattern"]):
                path = os.path.join(directory, name)
                if "complete" not in rule or os.path.exists(os.path.join(path, rule["complete"])):
                    found.append((int(name.rpartition(rule["step_after"])[2].partition(".")[0]), path))
        return sorted(found)

    def stop(self, process: subprocess.Popen, after: int) -> None:
        """What the server's Stop sends, once there is a checkpoint of a step after `after`"""
        end = time.monotonic() + 120
        while not [step for step, _ in self.checkpoints() if step > after]:
            assert process.poll() is None and time.monotonic() < end, self.finish(process, codes=())
            time.sleep(0.05)
        if WINDOWS:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)

    def query(self, sql: str) -> list[tuple]:
        with contextlib.closing(sqlite3.connect(os.path.join(self.run_dir, "metrics.db"))) as con:
            return con.execute(sql).fetchall()

    def meta(self) -> dict:
        return {key: json.loads(value) for key, value in self.query("SELECT key, value FROM meta")}

    def series(self, tag: str) -> list[tuple[int, float]]:
        return self.query(
            f"SELECT step, value FROM scalars JOIN tags ON tags.id = tag_id WHERE name = '{tag}' ORDER BY step"
        )

    def events(self, kind: str) -> list[int]:
        return [step for (step,) in self.query(f"SELECT step FROM events WHERE kind = '{kind}' ORDER BY rowid")]


def goes_on(p: Project, tags: tuple[str, str], every: int, command: list[str] | None = None, codes=(0,)) -> None:
    """Stopped, it saves where it is and ends; resumed from there, it trains its 200 steps to the end, none twice"""
    process = p.start(command)
    p.stop(process, after=0)
    p.finish(process, codes)
    step, checkpoint = p.checkpoints()[-1]
    record = p.meta()
    assert (record["status"], p.events("fit_end")) == ("interrupted", [step]) and step < 200
    assert record["schedule"]["total_steps"] == 200
    p.finish(p.start(command, resume=checkpoint))
    assert (p.meta()["status"], p.events("resume"), p.events("fit_end")) == ("finished", [step], [step, 200])
    assert p.checkpoints()[-1][0] == 200
    train, val = (p.series(tag) for tag in tags)
    assert [s for s, _ in train] == list(range(every, 201, every))
    assert [s for s, _ in val] == [50, 100, 150, 200] == p.events("val_start") == p.events("val_end")
    assert val[-1][1] < val[0][1], "it learns"


@pytest.mark.parametrize("name", sorted(os.listdir(TEMPLATES)))
def test_every_script_compiles(name):
    """Ensure that a template of a library that is not installed here is Python all the same."""
    with open(os.path.join(TEMPLATES, name, "train.py"), encoding="utf-8") as fp:
        compile(fp.read(), fp.name, "exec")


@needs("torch")
@pytest.mark.parametrize("command", [None, pytest.param(TORCHRUN, marks=NO_TORCHRUN)],
                         ids=["one process", "torchrun"])  # fmt: skip
def test_torch(tmp_path, command):
    """Ensure that the loop stops and goes on, also as two processes that a signal reaches at different steps."""
    p = Project("torch", tmp_path)
    p.configure(("steps = 600", "steps = 200"), ("sleep = 0.05", "sleep = 0.02"))
    # torchrun reports the signal that it passed on as its own failure
    goes_on(p, ("loss/train", "loss/val"), 1, command, codes=(1,) if command else (0,))


@needs("transformers", "accelerate")
@pytest.mark.parametrize("command", [None, pytest.param(TORCHRUN, marks=NO_TORCHRUN)],
                         ids=["one process", "torchrun"])  # fmt: skip
def test_huggingface(tmp_path, command):
    """Ensure that the callback records a Trainer, saves a checkpoint for a stop and lets it go on, in every process."""
    p = Project("huggingface", tmp_path)
    p.configure(("max_steps: 600", "max_steps: 200"), ("eval_steps: 100", "eval_steps: 50"), ("logging_steps: 5", "logging_steps: 10"),
                ("sleep: 0.03", "sleep: 0.02"))  # fmt: skip
    if command:
        p.configure(GLOO)
    goes_on(p, ("loss", "eval_loss"), 10, command, codes=(1,) if command else (0,))
    batches = 128 if command else 256  # of the 4096 samples per process and epoch
    assert p.meta()["schedule"] == {
        "total_steps": 200,
        "steps_per_epoch": batches,
        "epochs": 200 // batches + 1,
        "eval_every_steps": 50,
    }
    assert p.series("epoch")[-1] == (200, 200 // batches)
    assert len(p.checkpoints()) == 3, "save_total_limit"


@needs("transformers", "accelerate")
def test_the_trainer_state_is_the_last_file_of_a_checkpoint(tmp_path):
    """Ensure that the manifest's completeness marker is one: a Trainer killed right before it writes that file leaves all
    the others, and no checkpoint."""
    p = Project("huggingface", tmp_path)
    p.configure(("max_steps: 600", "max_steps: 1"))
    p.finish(p.start())
    whole = set(os.listdir(p.checkpoints()[-1][1]))
    killed = Project("huggingface", tmp_path / "killed")
    killed.configure(("save_steps: 50", "save_steps: 1"))
    code = (
        "import os, runpy\nfrom transformers import TrainerState\nTrainerState.save_to_json = lambda *_: os._exit(9)\n"
    )
    code += "runpy.run_path('train.py', run_name='__main__')"
    killed.finish(killed.start(["{python}", "-c", code, "--config", "{config}"]), codes=(9,))
    assert set(os.listdir(os.path.join(killed.run_dir, "checkpoint-1"))) == whole - {"trainer_state.json"}
    assert killed.checkpoints() == []


@NO_TORCHRUN
@pytest.mark.parametrize("name", [pytest.param("torch", marks=needs("torch")),
                                  pytest.param("huggingface", marks=needs("transformers", "accelerate"))])  # fmt: skip
def test_a_stop_that_one_process_sees_ends_all(tmp_path, name):
    """Ensure that the processes agree on it: else the one that ends alone breaks the others or lets them wait. The run
    counts as interrupted, although the process that records it got no signal."""
    p = Project(name, tmp_path)
    if name == "huggingface":
        p.configure(GLOO)
    with open(os.path.join(p.directory, "one.py"), "w", encoding="utf-8") as fp:
        fp.write(ONE_IS_STOPPED)
    p.finish(p.start(["one.py" if a == "train.py" else a for a in TORCHRUN]))
    assert (p.meta()["status"], p.events("fit_end"), p.checkpoints()[-1][0]) == ("interrupted", [60], 60)


@needs("jax", "flax", "optax")
def test_jax(tmp_path):
    """Ensure that the loop stops and goes on, and that the config with the defaults of its code is recorded."""
    p = Project("jax", tmp_path)
    p.configure(("steps = 600", "steps = 200\nsleep = 0.02"))
    goes_on(p, ("loss/train", "loss/val"), 1)
    config = json.loads(p.meta()["config"])
    assert (config["steps"], config["lr"], config["hidden"]) == (200, 0.01, 32)


@needs("jax", "flax", "optax")
def test_jax_is_stopped_by_another_process(tmp_path):
    """Ensure that a stop which only another process got ends this one, and that its run counts as interrupted."""
    p = Project("jax", tmp_path)
    code = """import runpy, jax, numpy as np
from jax.experimental import multihost_utils
jax.process_count = lambda: 2
multihost_utils.process_allgather = lambda asked: np.array([asked, True])
runpy.run_path("train.py", run_name="__main__")"""
    p.finish(p.start(["{python}", "-c", code, "--config", "{config}"]))
    assert (p.meta()["status"], p.events("fit_end"), p.checkpoints()[-1][0]) == ("interrupted", [1], 1)


@needs("pytorch_lightning", "jsonargparse")
def test_lightning(tmp_path):
    """Ensure that the project's LightningCLI completes the config, and that the server's launcher trains it."""
    p = Project("lightning", tmp_path)
    p.configure(("max_epochs: 10", "max_epochs: 2"), ("sleep: 0.03", "sleep: 0.0"))
    env = {**os.environ, "PYTHONPATH": p.directory}
    printed = subprocess.run([sys.executable, "-P", "-m", "train", "fit", "--config", p.config, "--print_config"],
                             cwd=p.directory, env=env, capture_output=True, text=True, check=False)  # fmt: skip
    assert "hidden: 32" in printed.stdout and "check_val_every_n_epoch" in printed.stdout, printed.stderr
    p.finish(p.start(["{python}", "-P", "-m", "expmgr.launch", "fit", "--config", "{config}"]))
    assert (p.meta()["status"], len(p.series("loss/train")), len(p.series("loss/val"))) == ("finished", 24, 2)
