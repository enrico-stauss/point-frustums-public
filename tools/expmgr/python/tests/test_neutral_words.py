"""expmgr's server and web UI work for any framework and dataset, so they name none, except where ALLOWED says why."""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCANNED = {"src": (".rs", ".sql"), "web": (".js", ".html", ".css")}
WORDS = re.compile(
    r"torch|lightning|jax|flax|optax|orbax|keras|tensorflow|hugging ?face|litdata|nuscenes|kitti|waymo", re.I
)

# (file, word in lower case): why this file has to name it
ALLOWED = {
    ("src/adapter.rs", "lightning"): "the preset `lightning-cli`: its command line, config keys and checkpoints",
    ("src/app/create.rs", "lightning"): "names the preset",
    ("src/app/lifecycle.rs", "lightning"): "names the preset",
    ("src/manifest.rs", "lightning"): "the preset is the default of `[adapter]`, as projects rely on it",
    ("src/manifest.rs", "litdata"): "the default of `[datasets].descriptors`, as projects rely on it",
    (
        "src/metrics.rs",
        "lightning",
    ): "reads the schedule under a Lightning trainer's names, as all older stores have it",
    ("src/app/legacy.rs", "lightning"): "imports TensorBoard runs, which Lightning writes into `lightning_logs`",
    ("src/db.rs", "torch"): "a comment in the schema, whose text is pinned by its hash (src/db/version.rs)",
    **{
        ("src/cli/init.rs", word): "the templates of `expmgr init` by name, with the packages they need"
        for word in ("torch", "lightning", "jax", "flax", "optax", "huggingface", "hugging face")
    },
    ("src/executor/ssh_host/prepare.rs", "torch"): "builds the project's torch extension on a host (`[build]`)",
}


def named() -> dict[tuple[str, str], list[int]]:
    """The lines per (file, word), without the test modules, which close a Rust file"""
    found: dict[tuple[str, str], list[int]] = {}
    for top, extensions in SCANNED.items():
        for directory, subdirectories, files in os.walk(os.path.join(ROOT, top)):
            if "vendor" in subdirectories:
                subdirectories.remove("vendor")
            for file in (name for name in files if name.endswith(extensions)):
                path = os.path.join(directory, file)
                with open(path, encoding="utf-8") as fp:
                    code = re.split(r"\n#\[cfg\(test\)\]\n(?:pub )?mod ", fp.read())[0]
                for number, line in enumerate(code.split("\n"), 1):
                    for word in {match.lower() for match in WORDS.findall(line)}:
                        found.setdefault((os.path.relpath(path, ROOT).replace(os.sep, "/"), word), []).append(number)
    return found


def test_the_core_names_no_framework_and_no_dataset():
    """Ensure that a framework or dataset is only named where it is meant, and that no exception outlives its reason."""
    found = named()
    new = [
        f"{file}:{line}: {word}"
        for (file, word), lines in sorted(found.items())
        if (file, word) not in ALLOWED
        for line in lines
    ]
    assert not new, (
        "the core works for any framework and dataset. Say what is meant without the name (behaviour of one belongs into "
        f"the project's expmgr.toml or python/expmgr), or add the file with a reason to ALLOWED in {__file__}:\n"
        + "\n".join(new)
    )
    stale = sorted(ALLOWED.keys() - found.keys())
    assert not stale, f"no longer named there, remove from ALLOWED in {__file__}: {stale}"
