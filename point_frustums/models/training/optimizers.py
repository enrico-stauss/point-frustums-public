import math
from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalize(matrix: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Approximately orthogonalize a matrix (replace its singular values by ~1, keep the singular vectors) with the
    quintic Newton-Schulz iteration of Muon (https://github.com/KellerJordan/Muon). Computed in float32: the matrices
    of this model are small, the bfloat16 of the reference implementation is a speed optimization for large ones.
    :param matrix: [A, B]
    :return: [A, B]
    """
    a, b, c = NS_COEFFICIENTS
    x = matrix.float()
    transpose = x.size(0) > x.size(1)
    if transpose:
        x = x.T
    x = x / x.norm().clamp(min=eps)  # spectral norm <= Frobenius norm <= 1
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transpose:
        x = x.T
    return x.to(matrix.dtype)


class MuonAdamW(Optimizer):
    """
    Muon for the hidden weight matrices and AdamW for all other parameters, in one optimizer so that a single learning
    rate scheduler drives both. A param group with `use_muon=True` is updated with Muon:
    - the momentum (an EMA of the gradients, Nesterov by default) is orthogonalized by Newton-Schulz; convolution
      weights [C_out, C_in, kh, kw] as matrices [C_out, C_in * kh * kw];
    - the update is scaled by 0.2 * sqrt(max(A, B)) to the RMS of a typical AdamW update ("Muon is Scalable for LLM
      Training", the `match_rms_adamw` of torch.optim.Muon), so that the learning rate and the decoupled weight decay
      tuned for AdamW carry over;
    - the momentum coefficient is betas[0] of the group, so that the momentum cycling of OneCycleLR (which sets the
      betas) applies to the Muon groups as well.
    All other groups are updated with AdamW (as torch.optim.AdamW without amsgrad).
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        params: Iterable[torch.Tensor] | Iterable[dict],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay, "nesterov": nesterov,
                    "ns_steps": ns_steps, "use_muon": False}  # fmt: skip
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["use_muon"] and any(p.ndim < 2 for p in group["params"]):
                raise ValueError("Muon groups may contain only matrices and convolution weights (ndim >= 2).")

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pylint: disable=arguments-differ
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group["use_muon"]:
                    self._muon(p, group)
                else:
                    self._adamw(p, group)
        return loss

    def _muon(self, p: torch.Tensor, group: dict):
        state = self.state[p]
        if not state:
            state["momentum_buffer"] = torch.zeros_like(p)
        momentum = group["betas"][0]
        buffer = state["momentum_buffer"]
        buffer.lerp_(p.grad, 1 - momentum)
        update = p.grad.lerp(buffer, momentum) if group["nesterov"] else buffer
        matrix = update.reshape(update.size(0), -1)
        update = orthogonalize(matrix, steps=group["ns_steps"]).view_as(p)
        scale = 0.2 * math.sqrt(max(matrix.shape))
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.add_(update, alpha=-group["lr"] * scale)

    def _adamw(self, p: torch.Tensor, group: dict):
        state = self.state[p]
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        beta1, beta2 = group["betas"]
        state["step"] += 1
        step = state["step"]
        state["exp_avg"].lerp_(p.grad, 1 - beta1)
        state["exp_avg_sq"].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 - beta2**step
        denominator = (state["exp_avg_sq"].sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.addcdiv_(state["exp_avg"], denominator, value=-group["lr"] / bias_correction1)
