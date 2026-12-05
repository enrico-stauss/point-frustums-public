"""
Parameter descriptions for a LightningCLI config, derived from the code the experiment runs (nothing is hard-coded):
walks the config along its `class_path`s and the type hints of the constructors (dataclasses included) and reads the
docstrings (reST `:param x:`, Google `Args:`, numpydoc via docstring_parser) and, for dataclass fields, the comments
next to or above the field.

    PYTHONPATH=<worktree>:<expmgr python> python -m expmgr.configdocs --config experiment.yaml

Prints JSON {path: description}; paths as in the config tree (`trainer.callbacks[2].init_args.monitor`). Unresolvable
parts are skipped (best effort).
"""

import argparse
import dataclasses
import importlib
import inspect
import json
import re
import sys
import typing
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

try:
    import docstring_parser
except ImportError:  # pragma: no cover
    docstring_parser = None

TOP_LEVEL = {
    "seed_everything": "Set to an int to run seed_everything with this value before classes instantiation; True for a "
    "random seed (LightningCLI).",
    "ckpt_path": "Path/URL of the checkpoint from which training is resumed (Trainer.fit).",
}


def load(path: str):
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _first_paragraph(text: str | None) -> str | None:
    if not text:
        return None
    return " ".join(text.strip().split("\n\n")[0].split())


def _parse(doc: str) -> dict[str, str]:
    out = {}
    # docstring_parser reads a leading section header (e.g. "Args:") as the summary line
    if doc.lstrip().split("\n", 1)[0].rstrip().endswith(":"):
        doc = "Summary.\n\n" + doc
    if docstring_parser is not None:
        # The automatic style detection misses e.g. Google docstrings without a summary line: try each style
        styles = [docstring_parser.DocstringStyle.AUTO, docstring_parser.DocstringStyle.GOOGLE,
                  docstring_parser.DocstringStyle.REST, docstring_parser.DocstringStyle.NUMPYDOC]  # fmt: skip
        for style in styles:
            try:
                params = docstring_parser.parse(doc, style=style).params
            except Exception:  # pylint: disable=broad-except
                continue
            for p in params:
                if p.description:
                    out.setdefault(p.arg_name, " ".join(p.description.split()))
            if out:
                break
    if not out:  # reST fallback
        for m in re.finditer(r":param\s+(\w+):\s*(.*?)(?=\n\s*:|\Z)", doc, re.S):
            out[m.group(1)] = " ".join(m.group(2).split())
    return out


def field_comments(cls) -> dict[str, str]:
    """`name: type = default  # comment` or comment lines directly above the field"""
    try:
        lines = inspect.getsource(cls).splitlines()
    except (OSError, TypeError):
        return {}
    out, above = {}, []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            above.append(stripped.lstrip("#").strip())
            continue
        m = re.match(r"(\w+)\s*:\s*[^#]+?(?:#\s*(.*))?$", stripped)
        if m and not stripped.startswith(("def ", "class ", "@", "return")):
            text = " ".join(above + ([m.group(2)] if m.group(2) else []))
            if text:
                out[m.group(1)] = text
        above = []
    return out


def param_docs(obj) -> dict[str, str]:
    """Parameter descriptions of a class (constructor and class docstring, along the MRO) or function"""
    docs: dict[str, str] = {}
    targets = []
    if inspect.isclass(obj):
        for klass in obj.__mro__:
            if klass is object:
                continue
            targets += [klass.__dict__.get("__init__"), klass]
            if dataclasses.is_dataclass(klass):
                for k, v in field_comments(klass).items():
                    docs.setdefault(k, v)
    else:
        targets.append(obj)
    for target in targets:
        doc = inspect.getdoc(target) if target is not None else None
        if doc:
            for k, v in _parse(doc).items():
                docs.setdefault(k, v)
    return docs


def hints(obj) -> dict[str, Any]:
    target = obj.__init__ if inspect.isclass(obj) and not dataclasses.is_dataclass(obj) else obj
    try:
        return typing.get_type_hints(target)
    except Exception:  # pylint: disable=broad-except
        return getattr(target, "__annotations__", {}) or {}


def unwrap(tp) -> tuple[Any, Any]:
    """(the class/dataclass a mapping value has, the element type of a sequence) from a type hint"""
    if tp is None:
        return None, None
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is None:
        return (tp if inspect.isclass(tp) else None), None
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", object)):
        for a in args:
            cls, elem = unwrap(a)
            if cls is not None and dataclasses.is_dataclass(cls):
                return cls, elem
        for a in args:
            cls, elem = unwrap(a)
            if elem is not None:
                return None, elem
        return None, None
    if inspect.isclass(origin) and issubclass(origin, Mapping):
        return None, None
    if inspect.isclass(origin) and issubclass(origin, Sequence) and args:
        return None, args[0]
    return None, None


def walk(node: Any, path: str, hint: Any, out: dict[str, str]) -> None:
    try:
        if isinstance(node, dict) and "class_path" in node:
            cls = load(node["class_path"])
            summary = _first_paragraph(inspect.getdoc(cls))
            if summary:
                out.setdefault(path, summary)
            docs, h = param_docs(cls), hints(cls)
            for key, value in (node.get("init_args") or {}).items():
                p = f"{path}.init_args.{key}"
                if key in docs:
                    out[p] = docs[key]
                walk(value, p, h.get(key), out)
        elif isinstance(node, dict):
            cls, _ = unwrap(hint)
            docs, h = (param_docs(cls), hints(cls)) if cls is not None and dataclasses.is_dataclass(cls) else ({}, {})
            for key, value in node.items():
                p = f"{path}.{key}" if path else str(key)
                if key in docs:
                    out[p] = docs[key]
                walk(value, p, h.get(key), out)
        elif isinstance(node, list):
            _, elem = unwrap(hint)
            for i, item in enumerate(node):
                walk(item, f"{path}[{i}]", elem, out)
    except Exception:  # pylint: disable=broad-except
        pass


def describe(config: dict) -> dict[str, str]:
    out = {k: v for k, v in TOP_LEVEL.items() if k in config}
    for key, value in config.items():
        if key == "trainer" and isinstance(value, dict):
            try:
                from pytorch_lightning import Trainer  # pylint: disable=import-outside-toplevel

                docs, h = param_docs(Trainer), hints(Trainer)
                for k, v in value.items():
                    p = f"trainer.{k}"
                    if k in docs:
                        out[p] = docs[k]
                    walk(v, p, h.get(k), out)
            except ImportError:
                pass
        elif key not in TOP_LEVEL:
            walk(value, key, None, out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    with open(args.config, encoding="utf-8") as fp:
        config = yaml.safe_load(fp) or {}
    print(json.dumps(describe(config)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
