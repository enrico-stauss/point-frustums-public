"""
What an artifact may be: any data of a run that has no table of its own (an overlay, a spectrogram, a table), shown by the
views of the project (README, Custom views). The rows are written by `MetricsStore.add_artifact`.

While a run trains on a host its whole store is copied here again and again, so artifacts are bounded: one of them by
EXPMGR_ARTIFACT_MB (default 4), all of a run by EXPMGR_ARTIFACTS_MB (default 64; 1 MB is 10^6 bytes). What does not fit
is left out and counted in the meta `artifacts_skipped`: it never ends a training.
"""

import json
import os
import re
from typing import Any

# <project>/<name>@v<version>: a new version is another type, so that a view never misreads the data of an older one
MEDIA_TYPE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}/[a-z0-9][a-z0-9._-]{0,63}@v[1-9][0-9]{0,3}")
KEY_CHARS = 200
META_BYTES = 4096  # the list of a run's artifacts holds the meta of each


def limits() -> tuple[int, int]:
    """The most bytes of one artifact and of all artifacts of a run"""
    return tuple(int(float(os.environ.get(f"EXPMGR_{name}_MB", mb)) * 1e6) for name, mb in (("ARTIFACT", 4), ("ARTIFACTS", 64)))  # fmt: skip


def _json(value: Any) -> str:
    """JSON that a browser parses: NaN and the infinities become null, as in the scalars"""
    try:
        return json.dumps(value, allow_nan=False)
    except ValueError:  # or a circular reference, which is raised again
        return json.dumps(json.loads(json.dumps(value), parse_constant=lambda _: None))


def encode(media_type: str, step: int, key: str, meta: dict | None, data: Any) -> tuple[str, int, str, str, bytes]:
    """
    An artifact as the store holds it.

    :raise ValueError, TypeError: for an argument that is wrong whatever the run (its size is not checked here)
    """
    if not isinstance(media_type, str) or not MEDIA_TYPE.fullmatch(media_type):
        raise ValueError(f"an artifact's media type is <project>/<name>@v<version> in lower case, e.g. "
                         f"my-project/spectrogram@v1, not {media_type!r}")  # fmt: skip
    if not isinstance(key, str) or not 0 < len(key) <= KEY_CHARS:
        raise ValueError(f"an artifact's key names what it shows in 1 to {KEY_CHARS} characters, not {key!r}")
    if meta is not None and not isinstance(meta, dict):
        raise TypeError(f"an artifact's meta is a dict, not {type(meta).__name__}")
    # The code of the job that writes it (set by the server), as for a rendered point cloud
    code = {"code": json.loads(os.environ["EXPMGR_CODE"])} if os.environ.get("EXPMGR_CODE") else {}
    if isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data)
    else:
        data = (data if isinstance(data, str) else _json(data)).encode()
    return media_type, int(step), key, _json({**(meta or {}), **code}), data
