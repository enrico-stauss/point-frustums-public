"""
Load a checkpoint for the analysis jobs. The code that runs may be newer than the run (expmgr lets the user choose the
worktree), so a config or weights that do not fit it end the job with one message instead of a partly loaded model.
"""

import os
import re
import sys
import tempfile
import types

import torch
import yaml
from jsonargparse import ArgumentError
from pytorch_lightning import LightningDataModule, LightningModule
from pytorch_lightning.cli import LightningCLI

from point_frustums import ROOT_DIR

CODE = os.path.dirname(ROOT_DIR)
_HINT = "Choose the code the run was trained with, or one that still builds the same model."


def _leaves(config, path: str = "") -> dict[str, object]:
    """The values of a nested config by dotted path (a list is one value)"""
    if not isinstance(config, dict) or not config:
        return {path: config}
    return {k: v for key, value in config.items() for k, v in _leaves(value, f"{path}.{key}" if path else key).items()}


def added_keys(config: dict, resolved: dict) -> list[str]:
    """The keys (`path=value`) this code added to a config with its own defaults; the run was trained without them"""
    given = _leaves(config)
    # A key below a value the config does set (null, a list) is not a missing one
    return [
        f"{path}={value}"
        for path, value in _leaves(resolved).items()
        if path not in given and not any(path.startswith(f"{g}.") for g in given)
    ]


def config_error(err: Exception, config_file: str) -> str:
    """What this code does not accept in a config: the key with its path, from the nested message of jsonargparse"""
    text = str(err).split("Given value type:")[0]  # the rest repeats the whole config
    refused = re.search(r"Option '([^']+)' is not accepted|does not accept option '([^']+)'|Key '([^']+)' is not", text)
    if refused is None:
        return f"error: {config_file} is not valid for the code in {CODE}: {' '.join(text.split())}. {_HINT}"
    parents = re.findall(r"Parser key \"([^\"]+)\"|Group '([^']+)' does not", text[: refused.end()])
    path = ".".join(["".join(p) for p in parents] + [next(g for g in refused.groups() if g)])
    return f"error: the code in {CODE} does not know the config key {path} of {config_file}. {_HINT}"


def load_weights(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load the weights strictly, or exit with the first keys that do not fit"""
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as err:
        own = model.state_dict()
        problems = {
            "missing in the checkpoint": [k for k in own if k not in state_dict],
            "unknown to this code": [k for k in state_dict if k not in own],
            "of another shape": [
                f"{k} {tuple(v.shape)}, here {tuple(own[k].shape)}"
                for k, v in state_dict.items()
                if k in own and v.shape != own[k].shape
            ],
        }
        found = [
            f"{len(keys)} {what} ({'; '.join(keys[:3])}{'; ...' if len(keys) > 3 else ''})"
            for what, keys in problems.items()
            if keys
        ]
        raise SystemExit(
            f"error: the checkpoint does not fit the model of the code in {CODE}: {', '.join(found) or err}. {_HINT}"
        ) from err


def load(
    config_file: str, ckpt: str, *, plain_train: bool = False, use_ema: bool = True
) -> tuple[LightningModule, LightningDataModule, dict]:
    """
    The model (evaluation mode, on the CPU), the data module and the checkpoint of a run.
    :param config_file: The run's config
    :param ckpt:
    :param plain_train: Whether training frames go without augmentation
    :param use_ema: When True (default), swap in EMA shadow weights if the model has them
    """
    # Of a `fit` config only what builds the model and the data: the subcommand's own keys (ckpt_path, ...) are rejected
    # without it, and the trainer section concerns the training (the code may lack one of its callbacks or loggers)
    with open(config_file, encoding="utf-8") as fp:
        config = yaml.safe_load(fp)
    config = {k: v for k, v in (config or {}).items() if k in ("seed_everything", "model", "data")}
    if not (config.get("data") or {}).get("init_args"):
        raise SystemExit(f"error: {config_file} is not the config of a run: it has no data.init_args")
    init_args = config["data"]["init_args"]
    augmentations = init_args.get("augmentations")
    if plain_train and isinstance(augmentations, dict) and "val" in augmentations:
        augmentations["train"] = augmentations["val"]
    init_args["num_workers"] = 1
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fp:
        # The order of some keys counts (`category_to_attributes` numbers the attributes)
        yaml.safe_dump(config, fp, sort_keys=False)
        path = fp.name
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        cli = LightningCLI(
            parser_kwargs={"parser_mode": "omegaconf", "exit_on_error": False},
            run=False,
            args=["--config", path, "--trainer.logger=false", "--trainer.accelerator=cpu", "--trainer.callbacks=[]"],
        )
    except ArgumentError as err:
        raise SystemExit(config_error(err, config_file)) from err
    finally:
        os.remove(path)
        sys.argv = argv
    resolved = cli.config.as_dict()
    if added := added_keys(config, {k: resolved[k] for k in ("model", "data")}):
        print(f"WARNING: the code in {CODE} has config keys the run was trained without; it uses its defaults: "
              f"{', '.join(added)}", file=sys.stderr, flush=True)  # fmt: skip
    model, dm = cli.model, cli.datamodule
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    load_weights(model, checkpoint["state_dict"])
    model.on_load_checkpoint(checkpoint)
    if use_ema and hasattr(model, "use_ema_weights"):
        model.use_ema_weights()
    model.eval()
    # The model's inference reads a few trainer attributes (e.g. the epoch a loss term starts at): a minimal stand-in
    model._trainer = types.SimpleNamespace(  # pylint: disable=protected-access
        training=False, current_epoch=int(checkpoint.get("epoch", 0)), sanity_checking=False, loggers=[],
        global_step=int(checkpoint.get("global_step", 0)),
    )  # fmt: skip
    dm.prepare_data()
    dm.setup("fit")
    if getattr(model, "_annotations", None) is None and hasattr(dm, "dataset"):
        model._annotations = dm.dataset.annotations  # pylint: disable=protected-access
    return model, dm, checkpoint
