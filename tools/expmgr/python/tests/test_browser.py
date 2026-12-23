"""dev/browser.py, which drives headless Chrome for the checks of the web UI"""

import json
import os
import subprocess
import sys

import pytest

DEV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "dev")
sys.path.insert(0, DEV)

from browser import CHROME  # noqa: E402


@pytest.mark.skipif(not os.path.exists(CHROME), reason="needs Chrome")
@pytest.mark.parametrize(("expression", "code"), [("1 + 1", 0), ("nothing.here", 1)], ids=["passes", "fails"])
def test_the_profile_of_chrome_is_deleted(tmp_path, expression, code):
    """Ensure that a check leaves nothing in the temporary directory, also one that fails."""
    script, temp = tmp_path / "script.json", tmp_path / "t"
    script.write_text(json.dumps([{"eval": expression}]), encoding="utf-8")
    temp.mkdir()
    env = {**os.environ, "TMPDIR": str(temp), "TEMP": str(temp), "TMP": str(temp)}
    command = [sys.executable, os.path.join(DEV, "browser.py"), str(script)]
    out = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == code, out.stdout + out.stderr
    assert not [name for name in os.listdir(temp) if name.startswith("expmgr-chrome-")], out.stderr
