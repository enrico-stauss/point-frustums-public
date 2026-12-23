"""
The runs of a training in external services (W&B, MLflow, Neptune): one per run directory, which a resume continues.

`expmgr.launch` names them before the loggers are created. A launch gives each logger an id of its own, a resume the
recorded one; an id in the config wins. The ids are the run meta `external_runs`, {logger: id} (the logger's class name,
numbered from the second one of a class on), so they go where the store goes, and a Restart or a Fork, whose store is a
new one, gets new ids. MLflow picks its ids itself: RecordExternalRuns stores them once the run exists.

DDP: rank 0 passes the ids to the ranks it starts through EXPMGR_EXTERNAL_RUNS. Ranks started by something else (torchrun,
another node) have none, and need none: Lightning creates the external run on the global rank 0 only.
"""

import inspect
import json
import os
import pydoc
import re
import sys
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from pytorch_lightning import Callback

from .store import MetricsStore

META = "external_runs"
ENV = "EXPMGR_EXTERNAL_RUNS"


@dataclass(frozen=True)
class Service:
    """How a logger takes the id of its run"""

    id_arg: str
    # Other arguments that name the run
    aliases: tuple[str, ...] = ()
    # Set with the id where the config has no value
    extra: dict = field(default_factory=dict)
    # Arguments that choose the run in another way and exclude an id
    excludes: tuple[str, ...] = ()
    # Longest id the service takes (None: it picks the id itself)
    max_length: int | None = None
    # The logger's attribute with the id of the created run, if `id_arg` takes that id
    created: str | None = None


# By the class name of the logger or of one of its bases, so that no service's package is imported
SERVICES = {
    # LightningCLI passes `resume: null`, which replaces the logger's own "allow": W&B would overwrite the run
    "WandbLogger": Service("id", aliases=("version",), extra={"resume": "allow"}, excludes=("resume_from", "fork_from"),
                           max_length=128, created="version"),
    "MLFlowLogger": Service("run_id", created="run_id"),
    # Neptune ignores a longer id. Lightning dropped this logger (a stub in 2.6.6)
    "NeptuneLogger": Service("custom_run_id", aliases=("with_id",), max_length=36),
}  # fmt: skip
# These continue in the version directory of the checkpoint (`expmgr.launch.continue_in`)
VERSIONED = {"TensorBoardLogger", "CSVLogger", "ExpmgrLogger"}


def class_names(cls) -> set[str]:
    """The names of a class and its bases (empty for what is no class, e.g. a function that returns a logger)"""
    return {base.__name__ for base in getattr(cls, "__mro__", ())}


def configured_class(entry):
    """The class of an entry of `trainer.logger` (the parser imported it when it checked the config)"""
    return pydoc.locate(str(getattr(entry, "class_path", "")))


def service_loggers(classes: list) -> Iterator[tuple[int, str, Service]]:
    """(index, key in the meta, service) of the loggers of an external service"""
    seen: Counter[str] = Counter()
    for index, cls in enumerate(classes):
        name = next((name for name in SERVICES if name in class_names(cls)), None)
        if name is not None:
            seen[name] += 1
            yield index, name if seen[name] == 1 else f"{name} {seen[name]}", SERVICES[name]


def new_id(run_dir: str, max_length: int) -> str:
    """`<group>-<name>-<random>` for the run directory `<group>/<name>/run`, in characters every service takes"""
    names = os.path.normpath(run_dir).split(os.sep)[-3:-1]
    label = re.sub(r"[^A-Za-z0-9_-]+", "-", "-".join(names)).strip("-")
    suffix = uuid.uuid4().hex[: min(8, max_length)]
    return f"{label[: max(0, max_length - len(suffix) - 1)]}-{suffix}".lstrip("-")


class LoggerArgs:
    """The arguments of a logger in the config: `init_args`, which LightningCLI fills with every parameter of the class,
    set or not, and `dict_kwargs` for those that only its **kwargs take"""

    def __init__(self, entry, cls):
        self._entry = entry
        self._init_args = getattr(entry, "init_args", None) or {}
        parameters = inspect.signature(cls).parameters.values()
        self._any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)

    def takes(self, arg: str) -> bool:
        return self._any or arg in self._init_args

    def get(self, arg: str):
        value = self._init_args.get(arg)
        return (getattr(self._entry, "dict_kwargs", None) or {}).get(arg) if value is None else value

    def set(self, arg: str, value) -> None:
        if arg in self._init_args:
            self._init_args[arg] = value
        else:
            self._entry.dict_kwargs = {**(getattr(self._entry, "dict_kwargs", None) or {}), arg: value}


def name_runs(loggers: list, recorded: dict[str, str], run_dir: str | None) -> tuple[dict[str, str], list[str]]:
    """
    Set the id of each external run in the logger's config.

    :param loggers: the entries of `trainer.logger`
    :param recorded: the ids of the run so far
    :param run_dir: of a first launch, which makes the ids that are missing; None: only the recorded ones are set
    :return: the ids by key, and the keys of the loggers left alone, whose run gets its id from the service
    """
    ids, unnamed = dict(recorded), []
    classes = [configured_class(entry) for entry in loggers]
    for index, key, service in service_loggers(classes):
        args = LoggerArgs(loggers[index], classes[index])
        if not args.takes(service.id_arg) or any(args.get(arg) for arg in service.excludes):
            ids.pop(key, None)
            unnamed.append(key)
            continue
        chosen = next((args.get(arg) for arg in (*service.aliases, service.id_arg) if args.get(arg)), None)
        if chosen is not None:
            ids[key] = str(chosen)
        elif key not in ids and run_dir is not None and service.max_length is not None:
            ids[key] = new_id(run_dir, service.max_length)
        if key not in ids:
            unnamed.append(key)
            continue
        if chosen is None:
            args.set(service.id_arg, ids[key])
        for arg, value in service.extra.items():
            if args.get(arg) is None and args.takes(arg):
                args.set(arg, value)
    return ids, unnamed


def prepare(loggers: list, db: str, run_dir: str, *, resumed: bool, global_zero: bool) -> "RecordExternalRuns | None":
    """Name the external runs of the configured loggers and record the ids. Returns the callback that records those the
    services pick, if there are any."""
    if not global_zero:
        _, unnamed = name_runs(loggers, json.loads(os.environ.get(ENV) or "{}"), None)
        return RecordExternalRuns(db, unnamed) if unnamed else None
    classes = [configured_class(entry) for entry in loggers]
    if resumed:
        unknown = [str(entry.class_path) for entry, cls in zip(loggers, classes)
                   if not class_names(cls) & (VERSIONED | SERVICES.keys())]  # fmt: skip
        if unknown:
            print(f"expmgr: {', '.join(unknown)}: unknown loggers, left as configured: whether they continue their run "
                  "is up to them", file=sys.stderr)  # fmt: skip
    if not any(service_loggers(classes)):
        return None
    store = MetricsStore(db)
    try:
        recorded = store.get_meta(META, {}) if resumed else {}
        ids, unnamed = name_runs(loggers, recorded, None if resumed else run_dir)
        store.set_meta(META, ids)
    finally:
        store.close()
    # Never removed: the ranks are started later, in the fit, and this process is the launch of one training
    os.environ[ENV] = json.dumps(ids)
    if resumed and unnamed:
        print(f"expmgr: {', '.join(unnamed)}: no external run to continue (none recorded for this run, or the config "
              "chooses it in another way), a new external run starts", file=sys.stderr)  # fmt: skip
    return RecordExternalRuns(db, unnamed) if unnamed else None


class RecordExternalRuns(Callback):
    """Records the ids that the services gave their runs (Lightning creates the runs just before `on_fit_start`)"""

    def __init__(self, db: str, keys: list[str]):
        self.db = db
        self.keys = keys

    def on_fit_start(self, trainer, pl_module) -> None:
        if not trainer.is_global_zero:
            return
        ids = {}
        for index, key, service in service_loggers([type(logger) for logger in trainer.loggers]):
            run_id = getattr(trainer.loggers[index], service.created, None) if service.created else None
            if key in self.keys and run_id:
                ids[key] = str(run_id)
        if not ids:
            return
        store = MetricsStore(self.db)
        try:
            store.set_meta(META, {**store.get_meta(META, {}), **ids})
        finally:
            store.close()
