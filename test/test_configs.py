"""The checkpoint callbacks of the repo's base config: the best checkpoint keeps one constant name"""

from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint

CONFIG = Path(__file__).parents[1] / "configs" / "point_frustums.yaml"


def _monitored_checkpoint_args() -> dict:
    """The init_args of the base config's one ModelCheckpoint that monitors the validation NDS"""
    callbacks = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["trainer"]["callbacks"]
    monitored = [
        c["init_args"]
        for c in callbacks
        if isinstance(c, dict) and c.get("init_args", {}).get("monitor") == "Metric/NDS/val"
    ]
    assert len(monitored) == 1, "the base config monitors the validation NDS with exactly one ModelCheckpoint"
    return monitored[0]


def test_best_checkpoint_has_a_constant_name():
    """Ensure that the base config names the best checkpoint best.ckpt and never versions the name."""
    init_args = _monitored_checkpoint_args()
    assert init_args.get("filename") == "best"
    assert init_args.get("enable_version_counter") is False


class _ImprovingModule(pl.LightningModule):
    """A tiny module whose validation NDS improves every epoch"""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.nds = 0.0

    def training_step(self, batch, batch_idx):
        return self.weight * 0.0

    def validation_step(self, batch, batch_idx):
        self.log("Metric/NDS/val", self.nds)

    def on_train_epoch_end(self):
        self.nds += 1.0

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(torch.zeros(2, 1), batch_size=1)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(torch.zeros(2, 1), batch_size=1)


def test_best_checkpoint_overwrites_its_file(tmp_path):
    """Ensure that an improving validation NDS overwrites best.ckpt in place and leaves no second checkpoint file,
    also when a best.ckpt of an earlier run already lies in the directory (enable_version_counter would write
    best-v1.ckpt next to it)."""
    (tmp_path / "best.ckpt").write_bytes(b"an earlier run's best")
    init_args = {**_monitored_checkpoint_args(), "dirpath": str(tmp_path)}
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        max_epochs=2,
        callbacks=[ModelCheckpoint(**init_args)],
        logger=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        accelerator="cpu",
        devices=1,
    )
    module = _ImprovingModule()
    trainer.fit(module)
    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == ["best.ckpt"]
    state = torch.load(tmp_path / "best.ckpt", map_location="cpu", weights_only=False)
    assert state["global_step"] == trainer.global_step, "the one file holds the last epoch, overwritten in place"
