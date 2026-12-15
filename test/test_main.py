"""The CLI saves config.yaml through expmgr's SaveConfigToLoggerDir when expmgr is importable, else as Lightning."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("with_expmgr,expected", [(True, "SaveConfigToLoggerDir"), (False, "SaveConfigCallback")])
def test_save_config_callback(with_expmgr, expected):
    paths = [ROOT, os.path.join(ROOT, "tools", "expmgr", "python")] if with_expmgr else [ROOT]
    proc = subprocess.run(
        [sys.executable, "-P", "-c", "import point_frustums.__main__ as m; print(m.SaveConfigToLoggerDir.__name__)"],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(paths)), capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == expected
