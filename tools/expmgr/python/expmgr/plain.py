"""Any config as plain values that JSON can hold, readable and equal for equal configs, without importing the libraries
that the values come from."""

import argparse
import dataclasses
import enum
import math
import os
import types
from collections.abc import Mapping, Sequence, Set
from typing import Any


def plain(value: Any) -> Any:
    """
    Dataclasses, namespaces and mappings become dicts; sequences, sets (sorted) and arrays lists; array scalars numbers;
    paths strings; enum members their value; classes and functions their dotted name. A number that JSON cannot hold (nan,
    inf) and everything else becomes its text, or its class name where that text would be its address in memory.
    """
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if value is None or isinstance(value, (bool, str)):
        return value if value is None or isinstance(value, bool) else str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else str(float(value))
    if isinstance(value, type) or isinstance(value, (types.FunctionType, types.BuiltinFunctionType)):
        return f"{value.__module__}.{value.__qualname__}"
    if dataclasses.is_dataclass(value):
        return {field.name: plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, (argparse.Namespace, types.SimpleNamespace)):
        return plain(vars(value))
    if isinstance(value, Mapping):
        return {str(plain(key)): plain(item) for key, item in value.items()}
    if isinstance(value, Set):
        return sorted((plain(item) for item in value), key=str)
    if isinstance(value, os.PathLike):
        return os.fsdecode(value)
    if hasattr(value, "tolist"):  # numpy, torch and jax: a number for a scalar
        return plain(value.tolist())
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [plain(item) for item in value]
    if type(value).__repr__ is object.__repr__ and type(value).__str__ is object.__str__:
        return f"{type(value).__module__}.{type(value).__qualname__}"
    return str(value)
