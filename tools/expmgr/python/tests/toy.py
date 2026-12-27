"""A tiny Lightning model and datamodule (CPU, seconds) to test the launcher, logger and callback end to end, and to
act as the training process in the Rust integration tests."""

import os
import time

import torch
from expmgr.rundata import files_fingerprint
from pytorch_lightning import Callback, LightningDataModule, LightningModule
from torch.utils.data import DataLoader, TensorDataset


class ToyModel(LightningModule):
    def __init__(self, lr: float = 0.05, sleep: float = 0.0, fail_at_step: int = -1):
        """
        :param lr: The learning rate of SGD
        :param sleep: Seconds to sleep in every training step (a slow training)
        :param fail_at_step: Raise an exception at this global step (a failing training)
        """
        super().__init__()
        self.save_hyperparameters()
        self.layer = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        if self.hparams.sleep:
            time.sleep(self.hparams.sleep)
        if self.global_step == self.hparams.fail_at_step:
            raise RuntimeError("toy failure")
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.layer(x), y)
        self.log("Loss/sum/train", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.layer(x), y)
        self.log("Loss/sum/val", loss)
        self.log("Metric/NDS/val", 1.0 / (1.0 + loss))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)


class ToyData(LightningDataModule):
    def __init__(self, n: int = 64, batch_size: int = 8, stream: str | None = None):
        """:param stream: a litdata stream directory, only named (expmgr records the datasets from the config)"""
        super().__init__()
        self.stream = stream
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(n, 4, generator=generator)
        self.data = TensorDataset(x, x.sum(1, keepdim=True))
        self.batch_size = batch_size

    def train_dataloader(self):
        return DataLoader(self.data, batch_size=self.batch_size)

    def val_dataloader(self):
        return DataLoader(self.data, batch_size=self.batch_size)


class DeclaredData(ToyData):
    """A datamodule that declares its dataset: the split files below `stream`"""

    def recorded_datasets(self) -> list[dict]:
        splits = {split: files_fingerprint(self.stream, [f"{split}.txt"]) for split in ("train", "val")}
        return [{"id": "toy/files", "splits": splits}]


class ToyFrames(Callback):
    """A project's own frame callback: pushes the first validation batch through every logger's media API"""

    def __init__(self, tag: str = "toy/0"):
        self.tag = tag

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.sanity_checking or batch_idx != 0:
            return
        points = batch[0].abs()  # [batch size, 4]: x, y, z and the intensity
        for logger in trainer.loggers:
            if hasattr(logger, "log_pointcloud"):
                logger.log_pointcloud(self.tag, trainer.global_step, points, source="val", sample="toy",
                                      epoch=trainer.current_epoch)  # fmt: skip


TENSORBOARD = """  - class_path: pytorch_lightning.loggers.TensorBoardLogger
    init_args:
      save_dir: /nonexistent/should/be/redirected
"""
EXPMGR_LOGGER = """  - class_path: expmgr.lightning.ExpmgrLogger
    init_args:
      save_dir: /nonexistent/should/be/redirected
"""
EXPMGR_CALLBACK = """  callbacks:
  - class_path: expmgr.lightning.ExpmgrCallback
    init_args:
      heartbeat_secs: 0
"""

TOY_FRAMES = """  callbacks:
  - class_path: toy.ToyFrames
"""


def write_config(path: str, run_dir: str, max_epochs: int = 2, sleep: float = 0.0, fail_at_step: int = -1,
                 loggers: str = TENSORBOARD, callbacks: str = "", stream: str | None = None,
                 data: str = "toy.ToyData") -> str:  # fmt: skip
    """:param loggers: the entries of trainer.logger (TENSORBOARD, EXPMGR_LOGGER), :param callbacks: trainer.callbacks,
    :param stream: data.init_args.stream, :param data: the class of the datamodule"""
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(
            f"""seed_everything: 0
trainer:
  accelerator: cpu
  max_epochs: {max_epochs}
  log_every_n_steps: 2
  enable_progress_bar: false
  enable_model_summary: false
  default_root_dir: /nonexistent/should/be/redirected
  logger:
{loggers}{callbacks}model:
  class_path: toy.ToyModel
  init_args:
    sleep: {sleep}
    fail_at_step: {fail_at_step}
data:
  class_path: {data}
"""
            + (f"  init_args:\n    stream: {stream}\n" if stream else "")
        )
    os.makedirs(run_dir, exist_ok=True)
    return path
