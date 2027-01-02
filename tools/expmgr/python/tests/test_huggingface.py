"""The Trainer callback where the template (test_templates.py) does not go: whole epochs, a dataset without a length, a
forgotten resume. Skipped without transformers; CI has it in the step Templates."""

import os
import signal
import sys

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("accelerate")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import expmgr  # noqa: E402
from expmgr.huggingface import ExpmgrCallback  # noqa: E402
from test_run import _db, events, meta, rows  # noqa: E402, F401  # `_db` is the fixture `db`
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402


class Line(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def forward(self, x, labels):
        return {"loss": torch.nn.functional.mse_loss(self.layer(x), labels)}


class Endless(torch.utils.data.IterableDataset):
    def __iter__(self):
        while True:
            yield {"x": torch.ones(1), "labels": torch.ones(1)}


class StopAt(TrainerCallback):
    def __init__(self, step: int):
        self.step = step

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == self.step - 1:
            signal.raise_signal(signal.SIGINT)


def fit(directory, *callbacks, train=None, resume=None, **arguments) -> None:
    data = [{"x": torch.ones(1) * i, "labels": torch.ones(1)} for i in range(8)]
    arguments = {
        "per_device_train_batch_size": 2,
        "logging_steps": 1,
        "use_cpu": True,
        "report_to": "none",
        **arguments,
    }
    with expmgr.run() as run:
        trainer = Trainer(Line(), TrainingArguments(str(directory), disable_tqdm=True, **arguments), train_dataset=train or data,
                          eval_dataset=data, callbacks=[ExpmgrCallback(run), *callbacks])  # fmt: skip
        trainer.train(resume_from_checkpoint=resume)


def test_a_stop_at_the_end_of_an_epoch_saves_and_does_not_evaluate(db, tmp_path):
    """Ensure that the Trainer's own work after an epoch does not keep a stopped training alive."""
    fit(tmp_path, StopAt(8), num_train_epochs=3, eval_strategy="epoch", save_strategy="epoch")
    assert meta(db)["schedule"] == {"total_steps": 12, "steps_per_epoch": 4.0, "epochs": 3, "eval_every_steps": 4}
    assert [event[:3] for event in events(db)] == [
        ("fit_start", None, None),
        ("val_start", 4, 0),
        ("val_end", 4, 0),
        ("fit_end", 8, 1),
    ]
    assert meta(db)["status"] == "interrupted"
    assert os.path.exists(tmp_path / "checkpoint-8" / "trainer_state.json")


def test_a_stop_saves_whatever_the_strategy(db, tmp_path):
    """Ensure that a run without a length, epochs or checkpoints of its own can go on after a stop all the same."""
    fit(tmp_path, StopAt(3), train=Endless(), max_steps=9, save_strategy="no", eval_strategy="no")
    assert (meta(db)["schedule"], meta(db)["status"]) == ({"total_steps": 9}, "interrupted")
    assert [name for name in os.listdir(tmp_path) if name.startswith("checkpoint")] == ["checkpoint-3"]
    assert rows(db, "SELECT count(*) FROM tags WHERE name = 'epoch'") == [(0,)]


def test_a_resume_that_the_trainer_does_not_get_is_an_error(db, tmp_path, monkeypatch):
    """Ensure that a resumed run is not silently trained from the start."""
    monkeypatch.setenv("EXPMGR_RESUME", str(tmp_path / "checkpoint-4"))
    with pytest.raises(ValueError, match="resume_from_checkpoint=run.resume"):
        fit(tmp_path, max_steps=2)
    assert meta(db)["status"] == "failed"
