# !/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys

from pytorch_lightning.cli import LightningCLI, SaveConfigCallback

try:
    # Saves config.yaml into the first logger's version directory also when that is not a TensorBoardLogger (an
    # ExpmgrLogger first); without expmgr no config can name an ExpmgrLogger, and Lightning's callback is the same.
    # Remove the fallback once expmgr is a dependency of point-frustums.
    from expmgr.launch import SaveConfigToLoggerDir
except ModuleNotFoundError as error:
    if error.name != "expmgr":
        raise
    SaveConfigToLoggerDir = SaveConfigCallback


def main():
    LightningCLI(parser_kwargs={"parser_mode": "omegaconf"}, save_config_callback=SaveConfigToLoggerDir)


if __name__ == "__main__":
    sys.exit(main())
