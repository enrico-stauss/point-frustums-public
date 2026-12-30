from typing import Any

import torch
from torch import Tensor, nn


class ModelEMA:
    """
    Exponential moving average of a module's floating-point parameters.

    Kept outside nn.Module registration so the live module's state_dict stays unchanged; persisted through
    Lightning's on_save_checkpoint / on_load_checkpoint hooks.

    Under DDP, each rank updates its own shadow from the post-AllReduce weights; this assumes weights stay identical
    across ranks (no cross-rank shadow broadcast is performed).
    """

    def __init__(self, module: nn.Module, decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}.")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {}
        self._backup: dict[str, Tensor] | None = None
        self.reset(module)

    @property
    def is_applied(self) -> bool:
        return self._backup is not None

    @property
    def backup(self) -> dict[str, Tensor] | None:
        return self._backup

    def reset(self, module: nn.Module) -> None:
        """Re-initialize shadow weights from the module's current floating-point parameters."""
        self.num_updates = 0
        self._backup = None
        self.shadow = {
            name: param.detach().clone() for name, param in module.named_parameters() if param.is_floating_point()
        }

    def reset_from_state_dict(self, state_dict: dict[str, Tensor], prefix: str) -> None:
        """
        Re-initialize shadow weights directly from a checkpoint state_dict (needed because Lightning calls
        on_load_checkpoint before load_state_dict, when self.model still holds its initial weights).
        """
        self.num_updates = 0
        self._backup = None
        new_shadow: dict[str, Tensor] = {}
        for name, existing in self.shadow.items():
            key = f"{prefix}{name}"
            if key not in state_dict:
                raise KeyError(f"Expected checkpoint state_dict key '{key}' to initialize EMA shadow weights.")
            new_shadow[name] = state_dict[key].detach().to(device=existing.device, dtype=existing.dtype).clone()
        self.shadow = new_shadow

    def effective_decay(self) -> float:
        """Ramp decay from 0 toward self.decay over early steps so initial random weights fade quickly."""
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        """Advance the shadow parameters by one optimizer step."""
        self.num_updates += 1
        decay = self.effective_decay()
        weight = 1.0 - decay
        for name, param in module.named_parameters():
            if not param.is_floating_point():
                continue
            target = param.detach()
            shadow = self.shadow.get(name)
            if shadow is None or shadow.shape != target.shape:
                self.shadow[name] = target.clone()
                continue
            if shadow.device != target.device or shadow.dtype != target.dtype:
                shadow = shadow.to(device=target.device, dtype=target.dtype)
                self.shadow[name] = shadow
            shadow.lerp_(target, weight)

    @torch.no_grad()
    def apply(self, module: nn.Module) -> None:
        """Swap EMA shadow parameters into module, saving the live parameters for restore()."""
        if self._backup is not None:
            return
        self._backup = {}
        for name, param in module.named_parameters():
            if name not in self.shadow:
                continue
            self._backup[name] = param.detach().clone()
            param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self, module: nn.Module) -> None:
        """Restore the live parameters saved by apply()."""
        if self._backup is None:
            return
        for name, param in module.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name].to(device=param.device, dtype=param.dtype))
        self._backup = None

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {name: tensor.detach().cpu() for name, tensor in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.num_updates = int(state.get("num_updates", 0))
        loaded = state.get("shadow", {})
        self.shadow = {name: tensor.detach().clone() for name, tensor in loaded.items()}
        self._backup = None


class EMAMixin:
    """
    LightningModule mixin managing an optional ModelEMA on self.model.

    Updates shadow weights in on_train_batch_end whenever global_step advances (i.e. strictly after optimizer.step(),
    once per stepping batch even with gradient accumulation), resets shadow weights after init callbacks in
    on_fit_start when num_updates == 0, and swaps EMA weights in for val/test/predict.
    """

    model: nn.Module
    _ema: ModelEMA | None = None
    _ema_last_step: int = 0

    def _init_ema(self, ema_decay: float) -> None:
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}.")
        self.ema_decay = float(ema_decay)
        self._ema = ModelEMA(self.model, decay=self.ema_decay) if self.ema_decay > 0.0 else None
        self._ema_last_step = 0

    def _ema_model_prefix(self) -> str:
        for name, module in self.named_modules():  # type: ignore[attr-defined]
            if module is self.model:
                return f"{name}." if name else ""
        raise RuntimeError("Could not locate self.model in module hierarchy for EMA checkpoint handling.")

    def use_ema_weights(self) -> None:
        """Swap EMA shadow parameters into self.model when EMA is enabled."""
        if self._ema is not None:
            self._ema.apply(self.model)

    def restore_live_weights(self) -> None:
        """Restore live training parameters after use_ema_weights()."""
        if self._ema is not None:
            self._ema.restore(self.model)

    def on_fit_start(self) -> None:
        # Callbacks (e.g. ModelWeightsFromCheckpoint, WeightInitLSUV) mutate weights in their on_fit_start, which
        # Lightning runs before the module's hook; re-sync fresh EMA shadows so sanity validation uses those weights.
        if self._ema is not None and self._ema.num_updates == 0:
            self._ema.reset(self.model)

    def _ema_update_after_step(self) -> None:
        if self._ema is None:
            return
        step = int(self.global_step)  # type: ignore[attr-defined]
        if step > self._ema_last_step:
            self._ema.update(self.model)
            self._ema_last_step = step

    def on_validation_start(self) -> None:
        self.use_ema_weights()

    def on_validation_end(self) -> None:
        self.restore_live_weights()

    def on_test_start(self) -> None:
        self.use_ema_weights()

    def on_test_end(self) -> None:
        self.restore_live_weights()

    def on_predict_start(self) -> None:
        self.use_ema_weights()

    def on_predict_end(self) -> None:
        self.restore_live_weights()

    def _ema_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if self._ema is None:
            return
        # Always persist live weights in state_dict even if a callback saves during a validation swap
        if self._ema.is_applied and self._ema.backup is not None:
            state_dict = checkpoint.get("state_dict")
            if state_dict is not None:
                prefix = self._ema_model_prefix()
                for name, tensor in self._ema.backup.items():
                    key = f"{prefix}{name}"
                    if key not in state_dict:
                        raise KeyError(
                            f"Expected state_dict key '{key}' when restoring live weights for checkpoint save."
                        )
                    dst = state_dict[key]
                    state_dict[key] = tensor.detach().to(device=dst.device, dtype=dst.dtype).clone()
        checkpoint["ema"] = self._ema.state_dict()

    def _ema_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if self._ema is None:
            return
        if "ema" in checkpoint:
            self._ema.load_state_dict(checkpoint["ema"])
        elif "state_dict" in checkpoint:
            # Lightning runs on_load_checkpoint before load_state_dict; build shadow from checkpoint weights directly
            self._ema.reset_from_state_dict(checkpoint["state_dict"], prefix=self._ema_model_prefix())
        else:
            self._ema.reset(self.model)
