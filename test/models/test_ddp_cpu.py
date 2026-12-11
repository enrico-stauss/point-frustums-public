import json
import os

import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from point_frustums.models.point_frustums import PointFrustums

N_SAMPLES, BATCH_SIZE, ACCUMULATE, EPOCHS, WORLD_SIZE = 40, 2, 4, 2, 2


class OneCycleModule(pl.LightningModule):
    """A linear layer with the optimizer and schedule of PointFrustums, its setup and a weighted training sampler"""

    optimizer_name, lr_schedule, lr, final_div_factor = "adamw", "one_cycle", 1e-3, 1e3
    configure_optimizers = PointFrustums.configure_optimizers

    def __init__(self, out_dir: str):
        super().__init__()
        self.layer = nn.Linear(2, 1)
        self.out_dir = out_dir
        self.n_optimizer_steps = 0

    def setup(self, stage: str):
        # As PointFrustums.setup, which needs the dataloader at setup time
        self.trainer.fit_loop.setup_data()

    def train_dataloader(self) -> DataLoader:
        g = torch.Generator().manual_seed(0)
        weights = torch.rand(N_SAMPLES, generator=g) + 0.1
        sampler = WeightedRandomSampler(weights, num_samples=N_SAMPLES, replacement=True, generator=g)
        return DataLoader(TensorDataset(torch.randn(N_SAMPLES, 2, generator=g)), batch_size=BATCH_SIZE, sampler=sampler)

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).square().mean()

    def on_before_optimizer_step(self, optimizer):
        self.n_optimizer_steps += 1

    def on_train_end(self):
        scheduler = self.trainer.lr_scheduler_configs[0].scheduler
        result = {
            "sampler": type(self.trainer.train_dataloader.sampler).__name__,
            "batches_per_epoch": len(self.trainer.train_dataloader),
            "total_steps": scheduler.total_steps,
            "scheduler_steps": scheduler.last_epoch,
            "optimizer_steps": self.n_optimizer_steps,
        }
        with open(os.path.join(self.out_dir, f"rank{self.global_rank}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f)


def test_one_cycle_total_steps_under_ddp(tmp_path):
    """With 2 ranks, the weighted sampler is sharded (each rank draws half of the samples) and OneCycle spans exactly
    the optimizer steps of a rank, including the step of the last, incomplete accumulation of each epoch."""
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=WORLD_SIZE,
        strategy="ddp_spawn",
        max_epochs=EPOCHS,
        accumulate_grad_batches=ACCUMULATE,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(OneCycleModule(str(tmp_path)))

    batches = N_SAMPLES // WORLD_SIZE // BATCH_SIZE  # 10 batches per rank
    steps = EPOCHS * -(-batches // ACCUMULATE)  # 3 optimizer steps per epoch (4 + 4 + 2 batches)
    for rank in range(WORLD_SIZE):
        with open(tmp_path / f"rank{rank}.json", encoding="utf-8") as f:
            result = json.load(f)
        assert result == {
            "sampler": "DistributedSamplerWrapper",
            "batches_per_epoch": batches,
            "total_steps": steps,
            "scheduler_steps": steps,
            "optimizer_steps": steps,
        }
