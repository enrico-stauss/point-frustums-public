"""The CLI saves config.yaml through expmgr's SaveConfigToLoggerDir (into the first logger's version directory)."""

from expmgr.launch import SaveConfigToLoggerDir

import point_frustums.__main__ as cli


def test_save_config_callback():
    assert cli.SaveConfigToLoggerDir is SaveConfigToLoggerDir
