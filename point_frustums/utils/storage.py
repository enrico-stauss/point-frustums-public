"""
Minimal file access that works for local paths and S3-compatible object storage (AWS S3, Cloudflare R2, ...).

Remote paths use the ``s3://bucket/prefix`` scheme. Credentials and the endpoint are taken from the standard AWS
configuration chain of boto3 (and thereby litdata), never from arguments. Preferably select a profile of
~/.aws/config that sets ``endpoint_url`` (e.g. https://<account_id>.r2.cloudflarestorage.com), ``region = auto`` (R2)
and obtains the secret through ``credential_process`` (e.g. from the Keychain):

    AWS_PROFILE=<profile> python -m ...

The environment variables AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL and AWS_DEFAULT_REGION work as
well. A command that a server starts (expmgr's data jobs) names its profile with ``--profile``, see ``use_profile``.
"""

import hashlib
import os
import posixpath
import shutil
import tempfile
from collections.abc import Callable
from typing import Any, Optional

import boto3
from botocore.config import Config
from boto3.s3.transfer import TransferConfig
from litdata.streaming.fs_provider import S3FsProvider


def use_profile(profile: Optional[str]) -> None:
    """
    Select the AWS profile of this process and of the processes it starts (litdata's workers read the environment too),
    as AWS_PROFILE=<profile> would; None or "" keeps the environment as it is.
    """
    if profile:
        os.environ["AWS_PROFILE"] = profile


# Large files are transferred in ranged parts of 16MB, 4 at a time
TRANSFER_CONFIG = TransferConfig(multipart_threshold=16 * 2**20, multipart_chunksize=16 * 2**20, max_concurrency=4)


def is_remote(path: str) -> bool:
    return "://" in path


def join(path: str, *parts: str) -> str:
    """Join path components; uses forward slashes for remote paths."""
    if is_remote(path):
        return posixpath.join(path, *parts)
    return os.path.join(path, *parts)


def _provider(path: str, storage_options: Optional[dict[str, Any]] = None) -> S3FsProvider:
    if not path.startswith("s3://"):
        raise ValueError(f"Unsupported remote path '{path}', only s3:// (incl. S3-compatible storage) is supported")
    return S3FsProvider(storage_options=storage_options or {})


def exists(path: str, storage_options: Optional[dict[str, Any]] = None) -> bool:
    if is_remote(path):
        return _provider(path, storage_options).exists(path)
    return os.path.exists(path)


def read_bytes(path: str, storage_options: Optional[dict[str, Any]] = None) -> bytes:
    if not is_remote(path):
        with open(path, "rb") as f:
            return f.read()
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, posixpath.basename(path))
        _provider(path, storage_options).download_file(path, local)
        with open(local, "rb") as f:
            return f.read()


def write_file(local_path: str, path: str, storage_options: Optional[dict[str, Any]] = None) -> None:
    """Copy (local) or upload (remote) the file at local_path to path."""
    if is_remote(path):
        _provider(path, storage_options).upload_file(local_path, path)
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    # Write to a unique temporary file first so concurrent writers never collide and readers never see partial writes
    with tempfile.NamedTemporaryFile(dir=parent, delete=False) as tmp:
        tmp_path = tmp.name
    try:
        shutil.copyfile(local_path, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def write_bytes(data: bytes, path: str, storage_options: Optional[dict[str, Any]] = None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, posixpath.basename(path))
        with open(local, "wb") as f:
            f.write(data)
        write_file(local, path, storage_options)


def split_url(url: str) -> tuple[str, str]:
    """Split s3://bucket/key into (bucket, key)."""
    if not url.startswith("s3://"):
        raise ValueError(f"Unsupported remote path '{url}', only s3:// (incl. S3-compatible storage) is supported")
    bucket, _, key = url[len("s3://") :].partition("/")
    return bucket, key


def s3_client(
    storage_options: Optional[dict[str, Any]] = None,
    max_pool_connections: int = 10,
    profile: Optional[str] = None,
    max_attempts: Optional[int] = None,
) -> Any:
    """
    A boto3 S3 client (thread-safe) configured by the AWS configuration chain; storage_options are client kwargs.
    :param profile: The AWS profile to use instead of the default of the chain (e.g. a read-only one)
    :param max_attempts: How often a request is sent before it fails; None: as the configuration chain says (3)
    """
    retries = {"mode": "standard", "total_max_attempts": max_attempts} if max_attempts else None
    config = Config(max_pool_connections=max_pool_connections, retries=retries)
    session = boto3.session.Session(profile_name=profile) if profile else boto3.session.Session()
    return session.client("s3", config=config, **(storage_options or {}))


def list_files(prefix: str, client: Any = None) -> dict[str, int]:
    """
    List all files below a local directory or remote prefix.
    :return: {relative path (forward slashes): size in bytes}
    """
    files = {}
    if not is_remote(prefix):
        for root, _, names in os.walk(prefix):
            for name in names:
                path = os.path.join(root, name)
                files[os.path.relpath(path, prefix).replace(os.sep, "/")] = os.path.getsize(path)
        return files
    bucket, key = split_url(prefix)
    key = key.rstrip("/") + "/" if key else ""
    client = client or s3_client()
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key):
        for obj in page.get("Contents", []):
            files[obj["Key"][len(key) :]] = obj["Size"]
    return files


def sha256_file(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(2**20):
            sha.update(block)
    return sha.hexdigest()


def sha256(path: str, client: Any = None) -> str:
    """The sha256 hex digest of a local file or of a remote object, streamed without a temporary file."""
    if not is_remote(path):
        return sha256_file(path)
    bucket, key = split_url(path)
    digest = hashlib.sha256()
    for block in (client or s3_client()).get_object(Bucket=bucket, Key=key)["Body"].iter_chunks(2**20):
        digest.update(block)
    return digest.hexdigest()


def upload_file(
    local_path: str, url: str, client: Any = None, callback: Optional[Callable[[int], None]] = None
) -> None:
    """Upload a local file (in ranged parts if large); callback receives the bytes sent since its last call."""
    bucket, key = split_url(url)
    (client or s3_client()).upload_file(local_path, bucket, key, Config=TRANSFER_CONFIG, Callback=callback)


class _HashingWriter:
    """Write-only, non-seekable file: s3transfer then writes the ranged parts in order, so they can be hashed."""

    def __init__(self, f):
        self.f = f
        self.sha = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self.sha.update(data)
        return self.f.write(data)

    def seekable(self) -> bool:
        return False


def download_file(
    url: str, local_path: str, client: Any = None, callback: Optional[Callable[[int], None]] = None
) -> str:
    """
    Download a remote file (in ranged parts if large) to local_path, through a temporary file so that local_path never
    holds a partial file; callback receives the number of bytes received since its last call.
    :return: The sha256 hex digest of the content, computed while writing
    """
    bucket, key = split_url(url)
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    tmp = f"{local_path}.part"
    with open(tmp, "wb") as f:
        writer = _HashingWriter(f)
        (client or s3_client()).download_fileobj(bucket, key, writer, Config=TRANSFER_CONFIG, Callback=callback)
    os.replace(tmp, local_path)
    return writer.sha.hexdigest()
