from collections.abc import Sequence

import torch


class RunningMoments:
    """
    Running per-channel count, mean, variance, minimum and maximum of a stream of [N, C] batches, for statistics over
    datasets that do not fit into memory. The moments of each batch are merged with the parallel algorithm of Chan et
    al. in float64: the memory is constant, the result equals the statistics of the concatenated data up to rounding,
    and it is numerically stable (unlike accumulating sums and sums of squares).

    All points are weighted equally (pooled statistics). Averaging per-sample means and standard deviations instead
    weights the samples equally and underestimates the standard deviation by ignoring the spread between the samples.
    """

    def __init__(self, n_channels: int):
        self.n = 0
        self.mean = torch.zeros(n_channels, dtype=torch.float64)
        self.m2 = torch.zeros(n_channels, dtype=torch.float64)  # Sum of squared deviations from the mean
        self.min = torch.full((n_channels,), torch.inf, dtype=torch.float64)
        self.max = torch.full((n_channels,), -torch.inf, dtype=torch.float64)

    def update(self, x: torch.Tensor) -> RunningMoments:
        """
        Add a batch of observations.
        :param x: [N, C]
        """
        if x.ndim != 2 or x.shape[1] != self.mean.shape[0]:
            raise ValueError(f"Expected a batch of shape [N, {self.mean.shape[0]}], got {list(x.shape)}.")
        if x.shape[0] == 0:
            return self
        x = x.detach().to(device="cpu", dtype=torch.float64)
        batch = RunningMoments(x.shape[1])
        batch.n = x.shape[0]
        batch.mean = x.mean(dim=0)
        batch.m2 = (x - batch.mean).square().sum(dim=0)
        batch.min, batch.max = x.min(dim=0).values, x.max(dim=0).values
        return self.merge(batch)

    def merge(self, other: RunningMoments) -> RunningMoments:
        """Merge the moments of another (disjoint) set of observations into this one."""
        if other.n == 0:
            return self
        n = self.n + other.n
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.n / n)
        self.m2 = self.m2 + other.m2 + delta.square() * (self.n * other.n / n)
        self.n = n
        self.min = torch.minimum(self.min, other.min)
        self.max = torch.maximum(self.max, other.max)
        return self

    @property
    def var(self) -> torch.Tensor:
        """The unbiased (sample) variance."""
        return self.m2 / max(1, self.n - 1)

    @property
    def std(self) -> torch.Tensor:
        return self.var.sqrt()

    def as_dict(self, names: Sequence[str]) -> dict[str, dict[str, float]]:
        if len(names) != self.mean.shape[0]:
            raise ValueError(f"Got {len(names)} names for {self.mean.shape[0]} channels.")
        return {
            name: {"mean": float(mean), "std": float(std), "min": float(lo), "max": float(hi)}
            for name, mean, std, lo, hi in zip(names, self.mean, self.std, self.min, self.max)
        }
