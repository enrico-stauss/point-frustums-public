"""
The copy of a remote stream on the local disk that weighted sampling reads from.

Weighted sampling reads random items, for which litdata requests each one from the bucket, in every epoch, and caches
nothing: the GPU then waits for the data. So the chunks that a training reads are copied first, where the cache may hold
them: <cache_dir>/streams/<name>-<hash of the url>, a stream of its own (point_frustums.utils.stream_sync). Trainings of
one machine share the copy, which holds the chunks of all their selections.
"""

import hashlib
import os
import shutil
import time
from typing import Optional

from filelock import FileLock
from loguru import logger

from point_frustums.utils import catalog
from point_frustums.utils.stream_sync import Refused, sync


def copy_dir(stream: str, cache_dir: str) -> str:
    """Where the copy of a remote stream is, the same for every rank and every training with this cache."""
    stream = stream.rstrip("/")
    name = f"{stream.rsplit('/', 1)[-1]}-{hashlib.sha256(stream.encode()).hexdigest()[:8]}"
    return os.path.join(cache_dir, "streams", name)


def copy_chunks(stream: str, cache_dir: str, chunks: dict[str, dict[str, dict]]) -> None:
    """
    Copy chunks of a remote stream that the copy lacks. If it cannot hold them, they stay remote with a warning.
    :param chunks: {split: entries of its catalog}
    """
    copy = copy_dir(stream, cache_dir)
    os.makedirs(os.path.dirname(copy), exist_ok=True)
    # Another training of this machine may be copying: what it copied is held then
    with FileLock(f"{copy}.lock"):
        try:
            missing = sum(
                sync(stream, copy, dry_run=True, splits=[s], chunks=list(c))["bytes"] for s, c in chunks.items()
            )
            if missing > (free := shutil.disk_usage(cache_dir).free):
                logger.warning(
                    f"Not copying {stream} to {copy}: {missing / 1e9:.1f} GB are missing and {free / 1e9:.1f} GB free. "
                    "Every sample is read from the bucket, in every epoch; select fewer chunks or use a larger disk."
                )
                return
            logger.info(f"Copying {missing / 1e9:.1f} GB of {stream} to {copy}")
            start = time.monotonic()
            for split, entries in chunks.items():
                sync(stream, copy, splits=[split], chunks=list(entries))
            logger.info(f"Copied {missing / 1e9:.1f} GB in {time.monotonic() - start:.0f} s")
        except Refused as err:
            logger.warning(f"Not copying {stream} to {copy}, every sample is read from the bucket: {err}")


def copied(stream: str, cache_dir: str, split: str, entries: dict[str, dict]) -> Optional[str]:
    """The copy of a remote stream if it holds these chunks of a split, else None."""
    copy = copy_dir(stream, cache_dir)
    held = catalog.read_selection(copy, split) or {}
    complete = all(name in held and held[name]["sha256"] == entry["sha256"] for name, entry in entries.items())
    return copy if complete and os.path.exists(os.path.join(copy, split, "index.json")) else None
