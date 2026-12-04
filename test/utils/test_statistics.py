import pytest
import torch

from point_frustums.utils.statistics import RunningMoments


def batches(seed: int = 0) -> list[torch.Tensor]:
    """Batches of different sizes (one empty) whose means differ, so that the between-batch spread matters"""
    generator = torch.Generator().manual_seed(seed)
    sizes = [1, 7, 0, 1000, 33, 2]
    return [
        torch.randn(n, 3, generator=generator) * torch.tensor([1.0, 10.0, 0.1]) + 5 * i for i, n in enumerate(sizes)
    ]


def test_streamed_moments_equal_those_of_the_concatenated_data():
    moments = RunningMoments(3)
    for batch in batches():
        moments.update(batch)
    data = torch.cat(batches()).double()
    assert moments.n == data.shape[0]
    torch.testing.assert_close(moments.mean, data.mean(dim=0))
    torch.testing.assert_close(moments.std, data.std(dim=0))
    torch.testing.assert_close(moments.min, data.min(dim=0).values)
    torch.testing.assert_close(moments.max, data.max(dim=0).values)


def test_merge_of_partial_moments_equals_streaming_everything():
    first, second, everything = RunningMoments(3), RunningMoments(3), RunningMoments(3)
    for i, batch in enumerate(batches()):
        (first if i % 2 else second).update(batch)
        everything.update(batch)
    first.merge(second)
    assert first.n == everything.n
    torch.testing.assert_close(first.mean, everything.mean)
    torch.testing.assert_close(first.m2, everything.m2)


def test_stable_for_a_large_offset():
    """Sums of squares would cancel catastrophically here, the merged deviations do not"""
    moments = RunningMoments(1)
    generator = torch.Generator().manual_seed(1)
    for _ in range(10):
        moments.update(1e8 + torch.randn(1000, 1, generator=generator, dtype=torch.float64))
    assert moments.std.item() == pytest.approx(1.0, abs=0.05)


def test_empty_and_invalid_input():
    moments = RunningMoments(2).update(torch.zeros(0, 2))
    assert moments.n == 0 and torch.equal(moments.std, torch.zeros(2))
    with pytest.raises(ValueError):
        moments.update(torch.zeros(4, 3))
    with pytest.raises(ValueError):
        moments.as_dict(["a"])
    assert set(RunningMoments(2).update(torch.ones(3, 2)).as_dict(["a", "b"])["b"]) == {"mean", "std", "min", "max"}
