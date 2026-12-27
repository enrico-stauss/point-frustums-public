"""A PyTorch Lightning project that expmgr runs, stops and resumes: a small network learns sin(x). expmgr adds its logger
and callback at the launch, so nothing here names it. `python -m train` is the project's LightningCLI, which checks and
completes the configs (`[train].module` in expmgr.toml)."""

import time

import torch
from pytorch_lightning import LightningDataModule, LightningModule
from pytorch_lightning.cli import LightningCLI
from torch.utils.data import DataLoader, Dataset


class Sine(Dataset):
    def __init__(self, n: int, seed: int, sleep: float = 0.0):
        self.x = 6 * torch.rand(n, 1, generator=torch.Generator().manual_seed(seed)) - 3
        self.sleep = sleep

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        time.sleep(self.sleep)
        return self.x[i], torch.sin(self.x[i])


class SineData(LightningDataModule):
    def __init__(self, batch_size: int = 32, sleep: float = 0.0):
        """
        :param batch_size: Samples per step
        :param sleep: Seconds that a batch of the training takes to load
        """
        super().__init__()
        self.batch_size, self.sleep = batch_size, sleep

    def train_dataloader(self) -> DataLoader:
        return DataLoader(Sine(1920, seed=0, sleep=self.sleep / self.batch_size), self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(Sine(256, seed=1), self.batch_size)


class SineModel(LightningModule):
    def __init__(self, hidden: int = 32, lr: float = 0.01):
        """
        :param hidden: The width of the network
        :param lr: The learning rate of Adam
        """
        super().__init__()
        self.lr = lr
        self.network = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.network(x), y)
        self.log("loss/train", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("loss/val", torch.nn.functional.mse_loss(self.network(x), y))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


if __name__ == "__main__":
    LightningCLI(save_config_callback=None)
