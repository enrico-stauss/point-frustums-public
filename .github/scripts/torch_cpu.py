"""
CI on Linux: the arguments to install torch from PyTorch's CPU index in place of the locked PyPI build.

PyPI's Linux torch pulls in the CUDA libraries (several GB) that a CPU runner never loads. uv.lock and pyproject.toml
stay as they are (developers keep the PyPI build): `uv sync` leaves out torch, torchvision and the packages that only
torch's Linux-only dependencies bring in, and `uv pip install --no-deps` adds the CPU builds of the same versions.

Usage: `python torch_cpu.py exclude` prints `--no-install-package` arguments for `uv sync`, `python torch_cpu.py pins`
prints the locked `torch==...` and `torchvision==...`.
"""

import sys
import tomllib
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "uv.lock"
REPLACED = ("torch", "torchvision")


def excluded(packages: dict[str, dict]) -> set[str]:
    """torch, torchvision and every package reachable only through torch's dependencies for Linux (CUDA, triton)"""

    def dependencies(name: str) -> list[dict]:
        package = packages[name]
        optional = [d for group in package.get("optional-dependencies", {}).values() for d in group]
        return package.get("dependencies", []) + optional

    stack = [d["name"] for d in dependencies("torch") if "sys_platform == 'linux'" in d.get("marker", "")]
    closure = set()
    while stack:
        name = stack.pop()
        if name not in closure:
            closure.add(name)
            stack.extend(d["name"] for d in dependencies(name))
    # Keep what another package needs as well
    needed = {d["name"] for name in packages.keys() - closure - {"torch"} for d in dependencies(name)}
    return set(REPLACED) | (closure - needed)


def main(mode: str):
    with open(LOCK, "rb") as f:
        packages = {p["name"]: p for p in tomllib.load(f)["package"]}
    if mode == "exclude":
        print(" ".join(f"--no-install-package {name}" for name in sorted(excluded(packages))))
    elif mode == "pins":
        print(" ".join(f"{name}=={packages[name]['version']}" for name in REPLACED))
    else:
        raise SystemExit(f"Unknown mode {mode!r}: exclude or pins")


if __name__ == "__main__":
    main(sys.argv[1])
