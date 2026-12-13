import json
import os
import subprocess
import sys

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "aws_keychain_creds.py")
SECRET = "pf-test-secret-3f9c1a"
# The fake `security` below is a shell script, and the credential process reads the macOS Keychain
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell for the fake `security`")


def _run(tmp_path, service: str) -> subprocess.CompletedProcess:
    # A fake `security` that knows one Keychain item; the real Keychain is never read
    fake = tmp_path / "bin" / "security"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(
        "#!/bin/sh\n"
        '[ "$3" = pf-r2-rw ] || { echo "The specified item could not be found in the keychain." >&2; exit 44; }\n'
        f'[ "$4" = -w ] && {{ echo "{SECRET}"; exit 0; }}\n'
        "echo 'keychain: \"/x/login.keychain-db\"'\n"
        'echo \'    "acct"<blob>="AKIATEST"\'\n'
    )
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run([sys.executable, SCRIPT, service], env=env, capture_output=True, text=True, check=False)


def test_credential_process_output(tmp_path):
    result = _run(tmp_path, "pf-r2-rw")
    assert result.returncode == 0
    assert json.loads(result.stdout) == {"Version": 1, "AccessKeyId": "AKIATEST", "SecretAccessKey": SECRET}


def test_missing_item_fails_without_output(tmp_path):
    result = _run(tmp_path, "pf-r2-ro")
    assert result.returncode != 0 and result.stdout == "" and SECRET not in result.stderr
