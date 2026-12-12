import os
import sys
from typing import Optional

import yaml
from loguru import logger


def data_root_getter(dataloader, version, root_dir, data_root: Optional[str] = None) -> Optional[str]:
    """
    The local root of the raw dataset from `.data-root.yaml`, or `data_root` (which is then stored there). A missing
    root is asked for on a terminal; without one (nohup, a DDP rank, a remote launch) input() would fail with an EOFError
    or block, and a training from the streaming format does not need the raw root at all: return None instead and let
    the code that reads the raw dataset fail (see `require_data_root`).
    """
    filepath = os.path.abspath(f"{root_dir}/../.data-root.yaml")

    if os.path.exists(filepath):
        with open(filepath, "r", encoding="UTF-8") as data_root_file:
            data_roots = yaml.load(data_root_file, Loader=yaml.FullLoader)
        if data_roots is None:
            data_roots = {}
    else:
        data_roots = {}
    stored = {k: dict(v) for k, v in data_roots.items()}

    if data_root is not None:
        if dataloader not in data_roots:
            data_roots[dataloader] = {}
        data_roots[dataloader][version] = os.path.abspath(data_root)

    try:
        data_root = data_roots[dataloader][version]
    except KeyError as err:
        if sys.stdin is None or not sys.stdin.isatty():
            logger.warning(f"No data root for '{dataloader}/{version}' in {filepath} and no terminal to ask for one")
            return None
        data_root = input(f"Please enter the absolute path to the local dataset '{dataloader}/{version}': ")
        data_root = os.path.abspath(data_root)
        if not os.path.exists(data_root):
            raise ValueError("The specified directory does not exist.") from err

        if dataloader in data_roots:
            data_roots[dataloader].update({version: data_root})
        else:
            data_roots[dataloader] = {version: data_root}

    # Write only a change: the ranks of a DDP training look up the root at the same time, and a rank that reads while
    #   another one rewrites the file would find it empty
    if data_roots != stored:
        with open(filepath, "w", encoding="UTF-8") as data_root_file:
            yaml.dump(data_roots, data_root_file)

    logger.debug(f"Local data root: {data_root}")
    return data_root


def stored_data_root(dataloader, version, root_dir) -> Optional[str]:
    """
    The root of `dataloader/version` from `.data-root.yaml` if it holds the version's directory on this machine, else
    None. Unlike `data_root_getter` it neither asks nor writes the file: tests that need the raw dataset skip without it
    (CI, a fresh checkout).
    """
    filepath = os.path.abspath(f"{root_dir}/../.data-root.yaml")
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r", encoding="UTF-8") as data_root_file:
        data_root = ((yaml.safe_load(data_root_file) or {}).get(dataloader) or {}).get(version)
    return data_root if data_root is not None and os.path.isdir(os.path.join(data_root, version)) else None


def require_data_root(data_root: Optional[str], dataloader, version) -> str:
    """The data root returned by `data_root_getter`, or a clear error where the raw dataset is read without one"""
    if data_root is None:
        raise RuntimeError(
            f"No data root for the raw dataset '{dataloader}/{version}': pass `data_root` or add it to .data-root.yaml"
            " (the prompt for it needs a terminal)."
        )
    return data_root
