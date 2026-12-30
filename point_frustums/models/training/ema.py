import torch
from torch import Tensor, nn


class ModelEMA:
    """
    Exponential moving average of a module's floating-point parameters.

    Kept outside nn.Module registration so the live module's state_dict stays unchanged; persisted through
    Lightning's on_save_checkpoint / on_load_checkpoint hooks.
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
