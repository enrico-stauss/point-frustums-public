import pytest
import torch

from point_frustums.models.training.target_assignment import dynamic_k, limit_positives_to_k

DEVICES = (
    ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
)


def ious() -> tuple[torch.Tensor, torch.Tensor]:
    """IoUs [N=40, M=4] of 4 targets: poor predictions (0.1), good ones (0.9), mixed and a target with 3 candidates"""
    iou = torch.zeros(40, 4)
    iou[:30, 0] = 0.1
    iou[:30, 1] = 0.9
    iou[:6, 2] = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.1])
    iou[:3, 3] = 0.05
    return iou, torch.tensor([30, 30, 6, 3])


def test_iou_sum():
    iou, n_candidates = ious()
    k = dynamic_k(iou, n_candidates, "iou_sum", min_k=2, max_k=20)
    torch.testing.assert_close(k, torch.tensor([2.0, 18.0, 3.1, 2.0]))


def test_quality_mass():
    iou, n_candidates = ious()
    k = dynamic_k(iou, n_candidates, "quality_mass", min_k=2, max_k=20, quality_mass=3.0)
    # 0.1: 30 needed, limited to max_k; 0.9: 4 (2.7 < 3 after 3); 1.0+0.8+0.6+0.4 = 2.8 < 3 -> 5; 3 candidates
    torch.testing.assert_close(k, torch.tensor([20.0, 4.0, 5.0, 3.0]))
    # The lower bound applies, but not beyond the candidates: the target with 3 candidates keeps 3
    k = dynamic_k(iou, n_candidates, "quality_mass", min_k=5, max_k=20, quality_mass=3.0)
    torch.testing.assert_close(k, torch.tensor([20.0, 5.0, 5.0, 3.0]))


def test_quality_mass_of_a_target_without_candidates():
    # A target without candidates keeps a supply of 1: a zero supply would stop the Sinkhorn iteration
    iou, _ = ious()
    k = dynamic_k(iou, torch.tensor([30, 30, 6, 0]), "quality_mass", min_k=5, max_k=20, quality_mass=3.0)
    torch.testing.assert_close(k, torch.tensor([20.0, 5.0, 5.0, 1.0]))


def test_quality_mass_of_class_probability_and_iou():
    iou, n_candidates = ious()
    probability = torch.full_like(iou, 0.25)
    # The quality sqrt(0.25 * 0.9) = 0.47: 7 needed; sqrt(0.25 * 0.1) = 0.16: 19
    k = dynamic_k(iou, n_candidates, "quality_mass", min_k=2, max_k=20, quality_mass=3.0, probability=probability)
    torch.testing.assert_close(k[:2], torch.tensor([19.0, 7.0]))
    # The exponents (0, 1) ignore the probability
    k = dynamic_k(iou, n_candidates, "quality_mass", 2, 20, 3.0, probability=probability, quality_exponents=(0.0, 1.0))
    torch.testing.assert_close(k, torch.tensor([20.0, 4.0, 5.0, 3.0]))


def test_unknown_strategy():
    with pytest.raises(ValueError):
        dynamic_k(*ious(), "unknown")


@pytest.mark.parametrize("device", DEVICES)
def test_limit_positives_to_k(device: str):
    g = torch.Generator().manual_seed(0)
    n, m = 200, 5
    pi = torch.rand(n, m, generator=g)
    match_index = torch.randint(-1, m, (n,), generator=g)
    k = torch.tensor([1.0, 2.5, 4.0, 1000.0, 0.2])
    limited = limit_positives_to_k(match_index.to(device), pi.to(device), k.to(device)).cpu()

    for t in range(m):
        own = (match_index == t).nonzero()[:, 0]
        expected = own[torch.argsort(pi[own, t], descending=True)[: int(torch.ceil(k[t]))]]
        assert set((limited == t).nonzero()[:, 0].tolist()) == set(expected.tolist()), t
    # The others are assigned to the background, the background stays background
    assert ((limited == match_index) | (limited == -1)).all()
    assert (limited[match_index == -1] == -1).all()


def test_limit_positives_without_foreground():
    match_index = torch.full((10,), -1)
    assert torch.equal(limit_positives_to_k(match_index, torch.rand(10, 3), torch.ones(3)), match_index)
