"""
The Hugging Face `Trainer` as a run of expmgr. The `with` block records the start, the end, an exception and the stop
signal; the callback what only the `Trainer` knows:

    with expmgr.run() as run:
        trainer = Trainer(..., callbacks=[ExpmgrCallback(run)])
        trainer.train(resume_from_checkpoint=run.resume)

A `checkpoint-*` directory is complete once it holds `trainer_state.json`, which the `Trainer` writes last (read in
transformers 5.27): the adapter's `[adapter.checkpoints]` has `complete = "trainer_state.json"`. With several processes
that says it of the main one's files only.
"""

import math
from contextlib import AbstractContextManager

import torch
from transformers import TrainerCallback

from .record import Run


def _steps_per_epoch(args, dataloader) -> int | None:
    try:
        return max(1, math.ceil(len(dataloader) / args.gradient_accumulation_steps))
    except TypeError:  # an iterable dataset without a length: the run has no epochs
        return None


class ExpmgrCallback(TrainerCallback):
    """Records the schedule, the logs, the evaluations and a resume; a stop becomes a saved checkpoint and the end of
    `train()`, with every `save_strategy`"""

    def __init__(self, run: Run):
        self.run = run
        self._evaluation: AbstractContextManager | None = None
        self._stopping = False

    def on_train_begin(self, args, state, control, train_dataloader=None, **kwargs):
        steps_per_epoch = _steps_per_epoch(args, train_dataloader)
        every = {"steps": state.eval_steps, "epoch": steps_per_epoch}.get(str(args.eval_strategy.value))
        self.run.scheduled(state.max_steps, steps_per_epoch=steps_per_epoch, eval_every_steps=every)
        if state.global_step:
            self.run.resumed(state.global_step)
        elif self.run.resume:
            raise ValueError(f"expmgr resumes this run from {self.run.resume}, but the Trainer starts at step 0: call "
                             "trainer.train(resume_from_checkpoint=run.resume)")  # fmt: skip

    def on_log(self, args, state, control, logs=None, **kwargs):
        # The Trainer's `epoch` is a fraction, runs are compared by whole ones: `Run` knows them
        numbers = {tag: v for tag, v in (logs or {}).items() if isinstance(v, (int, float)) and tag != "epoch"}
        self.run.log(numbers, state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        self.run.log({}, state.global_step)  # the sign of life between two logs
        self._stopping = self._asked_to_stop(args)
        if self._stopping:
            self.run.stop()  # another process may have got the signal, and this one records
            control.should_save = control.should_training_stop = True
            control.should_evaluate = False
        self._evaluating(state, control.should_evaluate)

    def on_epoch_end(self, args, state, control, **kwargs):
        if self._stopping:  # its checkpoint is written: end before the server's patience does
            control.should_save = control.should_evaluate = False
        self._evaluating(state, control.should_evaluate)

    def on_prediction_step(self, args, state, control, **kwargs):
        self._evaluating(state)
        self.run.beat(state.global_step, self.run._epoch(), "val")  # pylint: disable=protected-access

    def on_evaluate(self, args, state, control, **kwargs):
        self._evaluated()

    def on_predict(self, args, state, control, metrics, **kwargs):
        self._evaluated()

    def _evaluating(self, state, begins: bool = True) -> None:
        if begins and self._evaluation is None:
            self._evaluation = self.run.evaluating(state.global_step)
            self._evaluation.__enter__()

    def _evaluated(self) -> None:
        if self._evaluation is not None:
            self._evaluation.__exit__(None, None, None)
            self._evaluation = None

    def _asked_to_stop(self, args) -> bool:
        """Whether any process is: the signal does not reach all of them at the same step, and one that stops alone lets
        the others wait for it forever"""
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return self.run.should_stop
        flag = torch.tensor(int(self.run.should_stop), device=args.device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item())
