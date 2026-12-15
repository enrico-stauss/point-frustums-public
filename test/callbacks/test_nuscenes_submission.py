"""The submission callback writes into the first logger's version directory whatever that logger is."""

import os

import pytest
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import Logger, TensorBoardLogger

from point_frustums.callbacks.nuscenes_submission import CreateNuScenesSubmission, first_logger_dir


class VersionedLogger(Logger):
    """Not a TensorBoardLogger or CSVLogger, with a version directory of its own (as expmgr's ExpmgrLogger)"""

    def __init__(self, save_dir: str):
        super().__init__()
        self._save_dir = save_dir

    name, version = "lightning_logs", 0
    save_dir = property(lambda self: self._save_dir)
    log_dir = property(lambda self: os.path.join(self._save_dir, self.name, f"version_{self.version}"))

    def log_metrics(self, metrics, step=None):
        pass

    def log_hyperparams(self, params, *args, **kwargs):
        pass


@pytest.mark.parametrize("first", ["versioned", "tensorboard", "none"])
def test_submission_store_lands_in_the_first_loggers_directory(tmp_path, first):
    loggers = {
        "versioned": [VersionedLogger(str(tmp_path)), TensorBoardLogger(str(tmp_path))],
        "tensorboard": [TensorBoardLogger(str(tmp_path)), VersionedLogger(str(tmp_path))],
        "none": False,
    }[first]
    trainer = Trainer(accelerator="cpu", logger=loggers, default_root_dir=str(tmp_path), enable_progress_bar=False)
    expected = trainer.log_dir if first != "versioned" else os.path.join(tmp_path, "lightning_logs", "version_0")
    assert first_logger_dir(trainer) == expected
    os.makedirs(expected, exist_ok=True)
    CreateNuScenesSubmission().on_validation_epoch_start(trainer, None)
    assert os.path.exists(os.path.join(expected, "submission"))
