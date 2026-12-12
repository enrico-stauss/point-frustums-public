import socket
import uuid

import pytest

from point_frustums.utils import storage


@pytest.fixture(scope="session")
def endpoint():
    """A local S3 server (moto); the tests that use it are skipped without moto."""
    moto_server = pytest.importorskip("moto.server")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=port, verbose=False)
    server.start()
    yield f"http://127.0.0.1:{port}"
    server.stop()


@pytest.fixture
def bucket(endpoint, monkeypatch, tmp_path):
    """s3://<new bucket>/nuscenes on the local S3 server, with a recognizable secret in AWS_SECRET_ACCESS_KEY."""
    # Only the environment configures boto3; the user's profiles are never read
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "pf-test-secret-3f9c1a")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    name = f"stream-{uuid.uuid4().hex[:12]}"
    storage.s3_client().create_bucket(Bucket=name)
    return f"s3://{name}/nuscenes"
