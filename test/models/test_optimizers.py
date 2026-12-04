import math

import pytest
import torch

from point_frustums.models.training.optimizers import MuonAdamW, orthogonalize


def parameters(seed: int = 0) -> tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter]:
    torch.manual_seed(seed)
    return (torch.nn.Parameter(torch.randn(64, 32)), torch.nn.Parameter(torch.randn(16, 8, 3, 3)),
            torch.nn.Parameter(torch.randn(64)))  # fmt: skip


def set_gradients(params, step: int):
    generator = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator=generator)


def test_orthogonalize_flattens_the_singular_values():
    for shape in [(64, 32), (32, 64), (16, 72)]:
        singular_values = torch.linalg.svdvals(orthogonalize(torch.randn(shape)))
        # The quintic iteration does not converge to 1 exactly, it is tuned to land in about [0.7, 1.2] fast
        assert singular_values.min() > 0.5 and singular_values.max() < 1.3


def test_adamw_groups_match_torch_adamw():
    ours, reference = parameters(), parameters()
    optimizer = MuonAdamW([{"params": list(ours), "use_muon": False}], lr=1e-2, weight_decay=0.01)
    torch_optimizer = torch.optim.AdamW(list(reference), lr=1e-2, weight_decay=0.01)
    for step in range(5):
        set_gradients(ours, step)
        set_gradients(reference, step)
        optimizer.step()
        torch_optimizer.step()
    for p, q in zip(ours, reference):
        torch.testing.assert_close(p, q)


def test_muon_groups_match_torch_muon_on_matrices():
    """The 2D case agrees with torch.optim.Muon (match_rms_adamw); torch orthogonalizes in bfloat16, we in float32"""
    ours, reference = parameters()[0], parameters()[0]
    optimizer = MuonAdamW([{"params": [ours], "use_muon": True}], lr=1e-2, betas=(0.95, 0.999), weight_decay=0.01)
    torch_optimizer = torch.optim.Muon([reference], lr=1e-2, momentum=0.95, weight_decay=0.01,
                                       adjust_lr_fn="match_rms_adamw")  # fmt: skip
    for step in range(5):
        set_gradients([ours], step)
        set_gradients([reference], step)
        optimizer.step()
        torch_optimizer.step()
    initial = parameters()[0]
    torch.testing.assert_close(ours - initial, reference - initial, rtol=0.05, atol=2e-3)


def test_muon_update_of_a_convolution_weight():
    weight = torch.nn.Parameter(torch.zeros(16, 8, 3, 3))
    optimizer = MuonAdamW([{"params": [weight], "use_muon": True}], lr=1.0, betas=(0.0, 0.999), weight_decay=0.0,
                          nesterov=False)  # fmt: skip
    weight.grad = torch.randn(16, 8, 3, 3)
    optimizer.step()
    # One step without momentum: minus the orthogonalized gradient as a [16, 72] matrix, scaled by 0.2 * sqrt(72)
    expected = -0.2 * math.sqrt(72) * orthogonalize(weight.grad.reshape(16, 72)).view(16, 8, 3, 3)
    torch.testing.assert_close(weight.detach(), expected)


def test_muon_rejects_vectors():
    with pytest.raises(ValueError):
        MuonAdamW([{"params": [torch.nn.Parameter(torch.zeros(4))], "use_muon": True}])


def test_one_cycle_drives_both_groups():
    """OneCycleLR sets the lr and cycles betas[0] in all groups: the momentum of the Muon groups follows"""
    matrix, conv, vector = parameters()
    optimizer = MuonAdamW(
        [{"params": [matrix, conv], "use_muon": True}, {"params": [vector], "use_muon": False}], lr=5e-3
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=5e-3, total_steps=10, div_factor=50)
    lrs, betas = [], []
    for step in range(10):
        set_gradients([matrix, conv, vector], step)
        optimizer.step()
        scheduler.step() if step < 9 else None
        lrs.append([g["lr"] for g in optimizer.param_groups])
        betas.append([g["betas"][0] for g in optimizer.param_groups])
    assert all(a == b for a, b in lrs) and all(a == b for a, b in betas)
    assert max(lr for lr, _ in lrs) == pytest.approx(5e-3, rel=0.05)
    assert min(b for b, _ in betas) == pytest.approx(0.85, abs=0.01)
    state = optimizer.state_dict()
    restored = MuonAdamW([{"params": [matrix, conv], "use_muon": True}, {"params": [vector], "use_muon": False}])
    restored.load_state_dict(state)
    assert restored.param_groups[0]["use_muon"] and not restored.param_groups[1]["use_muon"]
    torch.testing.assert_close(restored.state[matrix]["momentum_buffer"], optimizer.state[matrix]["momentum_buffer"])
