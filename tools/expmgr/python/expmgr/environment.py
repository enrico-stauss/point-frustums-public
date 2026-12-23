"""
The environment a run trains in, recorded by the launcher as store meta `environment` (standard library only):

    {"python": "3.14.0", "platform": "Darwin arm64", "lock_sha256": "<sha256 of the worktree's uv.lock>" or null,
     "key_packages": ["torch"], "packages": {"numpy": "2.3.0", ...}}

`packages` are the installed distributions (normalized names), not what uv.lock names: experiments share an environment
that is not synced to each one's lock. `key_packages` are the ones a difference names first. Nothing in it identifies
the machine or its user (no paths, host names or variables).

A later launch of the run (a resume) replaces the record and, if the environment changed, appends
{"time", "changes"} to the meta list `environment_changes`. `changes` are rows {"name", "from", "to"} (null: not
installed); the server compares two runs in the same form (src/environment.rs), held together by
tests/data/environment_changes.json.
"""

import hashlib
import importlib.metadata
import platform
import re
import sys
import time

LOCK_FILE = "uv.lock"
# The changes named in the log; the store has all of them
LOGGED_CHANGES = 8


def installed_packages() -> dict[str, str]:
    """{normalized name: version}; of a distribution found twice the first one, which is the one imported"""
    packages: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        try:
            metadata = distribution.metadata
            name, version = metadata.get("Name"), metadata.get("Version")
        except Exception:  # pylint: disable=broad-except
            continue  # Broken metadata fails in many ways, and none of them may stop a training
        if name and version:
            packages.setdefault(re.sub(r"[-_.]+", "-", name).lower(), version)
    return dict(sorted(packages.items()))


def lock_sha256(path: str = LOCK_FILE) -> str | None:
    try:
        with open(path, "rb") as fp:
            return hashlib.file_digest(fp, "sha256").hexdigest()
    except OSError:
        return None


def collect(key_packages: tuple[str, ...]) -> dict:
    """The record of this process; a training's working directory is its worktree, hence the lock's"""
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "lock_sha256": lock_sha256(),
        "key_packages": list(key_packages),
        "packages": installed_packages(),
    }


def changes(before: dict, after: dict) -> list[dict]:
    """What differs, the most telling first: python, platform, the key packages, then changed, added and removed ones.
    The lock is left out: it belongs to the code, and another lock does not change what is installed."""
    old, new = before["packages"], after["packages"]
    key = [*after["key_packages"], *before["key_packages"]]

    def order(name: str) -> tuple:
        if name in key:
            return 0, key.index(name), name
        return (1 if name in old and name in new else 2 if name in new else 3), 0, name

    rows = [{"name": name, "from": before[name], "to": after[name]} for name in ("python", "platform")]
    names = sorted(old.keys() | new.keys(), key=order)
    rows += [{"name": name, "from": old.get(name), "to": new.get(name)} for name in names]
    return [row for row in rows if row["from"] != row["to"]]


def describe(rows: list[dict]) -> str:
    def text(row: dict) -> str:
        if row["from"] is None:
            return f"{row['name']} {row['to']} added"
        if row["to"] is None:
            return f"{row['name']} {row['from']} removed"
        return f"{row['name']} {row['from']} -> {row['to']}"

    more = len(rows) - LOGGED_CHANGES
    return ", ".join(map(text, rows[:LOGGED_CHANGES])) + (f" and {more} more" if more > 0 else "")


def record(store, key_packages: tuple[str, ...] = ()) -> None:
    """Write the environment of this launch into the run's store, and warn if the previous launch had another one"""
    try:
        environment = collect(key_packages)
        before = store.get_meta("environment")
        rows = changes(before, environment) if before else []
        if rows:
            history = store.get_meta("environment_changes")
            history = history if isinstance(history, list) else []
            store.set_meta("environment_changes", [*history, {"time": time.time(), "changes": rows}])
    except Exception as error:  # pylint: disable=broad-except
        # The training goes on, and the previous launch's record must not describe this one
        print(f"expmgr: the environment of this launch is not recorded: {error!r}", file=sys.stderr)
        store.delete_meta("environment")
        return
    if rows:
        print(f"expmgr: warning: the environment changed since the previous launch of this run: {describe(rows)}",
              file=sys.stderr)  # fmt: skip
    store.set_meta("environment", environment)
