import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from point_frustums.geometry.utils import deg_to_rad


@dataclass(slots=True, frozen=False)
class ModelOutputSpecification:
    strides: list[tuple[int, int]]
    layer_sizes: list[tuple[int, int]]
    layer_sizes_flat: list[int]
    total_size: int


@dataclass(slots=True, frozen=True)
class Predictions:
    score_vfl_factor: float = 0.3
    score_threshold: float = 0.1
    top_k: int = 1_000
    n_detections: int = 100
    nms_threshold: float = 0.6


@dataclass(slots=True, frozen=True)
class Logging:
    """
    :param frequency_log_train_sample: deprecated and ignored, the frames are logged by the callback
        point_frustums.logging.LogFrames (train_every_n_steps); accepted for one release so old configs validate
    :param frequency_log_val_sample: deprecated and ignored, see LogFrames (val_samples)
    :param render_target_assignment: log the boxes of the target assignment to the loggers with a 3D viewer (wandb)
    """

    frequency_log_train_sample: int | None = None
    frequency_log_val_sample: int | None = None
    render_target_assignment: bool = False

    def __post_init__(self):
        if self.frequency_log_train_sample is not None or self.frequency_log_val_sample is not None:
            warnings.warn(
                "Logging.frequency_log_train_sample/frequency_log_val_sample are deprecated and ignored: configure "
                "the callback point_frustums.logging.LogFrames instead",
                FutureWarning,
                stacklevel=2,
            )


# No slots: Loss instances are used as defaults in Losses and jsonargparse (>=4.4x) converts dataclass defaults via vars()
@dataclass(frozen=True)
class Loss:
    active: bool = True
    weight: float = 1.0
    from_epoch: int = 0
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Losses:
    label: Loss
    attribute: Loss
    vfl: Loss
    center_radial: Loss = Loss(kwargs={"beta": 0.2})
    center_polar: Loss = Loss(kwargs={"beta": 0.5})
    center_azimuthal: Loss = Loss(kwargs={"beta": 0.5})
    wlh: Loss = Loss()
    orientation: Loss = Loss(kwargs={"beta": 0.1})
    velocity: Loss = Loss()

    @property
    def losses(self) -> list[str]:
        losses = list(self.__slots__)  # pylint: disable=no-member
        losses[losses.index("label")] = "class"
        return losses


@dataclass(frozen=True)
class TargetAssignment:
    # Parametrize the weights of {classification, IoU, radial distance}
    alpha: float = 1.2
    beta: float = 1.0
    gamma: float = 1.0

    # Scaling factor applied to the center distance before tanh
    kappa: float = 4.0

    # Minimum number of predictions assigned to each target
    min_k: int = 2
    # Limit the supply (maximum number of predictions assigned to each target)
    max_k: int = 20
    # The dynamic k (supply) of each target, from the IoUs of its max_k best predictions (sorted in descending order):
    #   iou_sum: the sum of the IoUs (OTA/SimOTA); grows from min_k as the predictions improve
    #   quality_mass: the number of predictions whose qualities accumulate to quality_mass (in descending order of the
    #       quality); many while the predictions are poor (max_k if they never reach it, but at most the number of
    #       candidates of the target), approaches quality_mass as the predictions approach a quality of 1
    dynamic_k: Literal["iou_sum", "quality_mass"] = "iou_sum"
    quality_mass: float = 3.0
    # quality_mass: the quality of a prediction for a target, p^a * IoU^b with the predicted probability p of the
    #   target class and quality_exponents = (a, b); (0, 1) is the IoU alone
    quality_exponents: tuple[float, float] = (0.5, 0.5)
    # Decode at most ceil(k) predictions per target (those with the largest share of the transport plan), the others
    #   are assigned to the background. Without the limit, the mass k of a target spreads over all candidates that are
    #   comparably good and the argmax decoding can assign many more predictions than k.
    limit_positives_to_k: bool = False

    # Stopping criterion for the Sinkhorn iteration
    threshold: float = 1e-5
    # Scaling factor used in the Sinkhorn iteration
    epsilon: float = 2e-1
    # The maximum number of iterations to perform
    max_iter: int = 2500
    # The KL penalties of the marginals of the unbalanced OT problem: (demand of the predictions, supply of the targets).
    #   Small values relax the marginal (a target may receive fewer predictions than its dynamic k), large values
    #   approach the balanced problem of OTA.
    rho: tuple[float, float] = (1.0, 1.0)

    # Configure the upper and lower bound multipliers for the RF sizes assigned to targets
    upper_bound_multiplier: float = 1.4
    lower_bound_multiplier: float = 0.4

    # The assignment of feature vectors to targets:
    #   optimal_transport: the solution of the (unbalanced) optimal transport problem between the predictions and the
    #       targets (classification, IoU and center distance cost), restricted to matching receptive fields
    #   points_in_box: as in range view detectors (RangeDet, arXiv:2103.10039): a feature vector is assigned to a
    #       target if the input frustum it is centered on contains a lidar point within the 3D box of the target (the
    #       closest point decides between targets); each target is assigned to the single featuremap layer whose range
    #       interval contains the distance of its center. Requires the AssignFrustumsToTargets augmentation.
    strategy: Literal["optimal_transport", "points_in_box"] = "optimal_transport"
    # points_in_box: {layer: [min_range, max_range)} in meters; RangeDet uses [0, 15), [15, 30), [30, 80] for the
    #   strides 1, 2 and 4. Targets outside all intervals are not assigned.
    level_ranges: dict[str, tuple[float, float]] | None = None


@dataclass(slots=True, kw_only=True)
class ConfigDiscretize:
    n_splits_azi: int
    n_splits_pol: int
    fov_azi_deg: tuple[float, float]
    fov_pol_deg: tuple[float, float]

    @property
    def fov_azi(self):
        return tuple(deg_to_rad(x) for x in self.fov_azi_deg)

    @property
    def fov_pol(self):
        return tuple(deg_to_rad(x) for x in self.fov_pol_deg)

    @property
    def range_pol(self):
        return self.fov_pol[1] - self.fov_pol[0]

    @property
    def range_azi(self):
        return self.fov_azi[1] - self.fov_azi[0]

    @property
    def delta_pol(self):
        return self.range_pol / self.n_splits_pol

    @property
    def delta_azi(self):
        return self.range_azi / self.n_splits_azi

    @property
    def n_splits(self):
        return self.n_splits_azi * self.n_splits_pol


@dataclass(slots=True, kw_only=True)
class DecoratorFunction:
    id: Literal["relative_angle", "distance_to_mean", "distance_to_mean_local", "distance_to_min"]
    channel: Literal["x", "y", "z", "radial", "azimuthal", "polar", "intensity", "timestamp"]
    std: float


@dataclass(slots=True, kw_only=True)
class ConfigDecorate:
    functions: Sequence[DecoratorFunction]
    channels_out: Sequence[str]

    @property
    def n_channels_out(self):
        return len(self.channels_out)


@dataclass(slots=True, kw_only=True)
class ConfigVectorize:
    layers: Sequence[int]

    @property
    def n_channels_out(self):
        if len(self.layers) == 0:
            return None
        return self.layers[-1]


@dataclass(slots=True, kw_only=True)
class ConfigReduce:
    layers: Sequence[int]

    @property
    def n_channels_out(self):
        if len(self.layers) == 0:
            return None
        return self.layers[-1]


@dataclass(slots=True, kw_only=True)
class ConfigRotaryAxis:
    """One coordinate of the rotary position encoding of the TFE self attention."""

    # "longitudinal" / "lateral": the horizontal position along / perpendicular to the center ray of the frustum (m,
    # from the x and y channels); otherwise the name of an input channel (e.g. "timestamp")
    axis: str
    # One rotation pair per wavelength, in the unit of the axis (m, s)
    wavelengths: Sequence[float]
    # The normalization std of an input channel, which restores its unit (value * std); 1 for the metric axes
    std: float = 1.0


@dataclass(slots=True, kw_only=True)
class ConfigTransformerFrustumEncoder:
    n_channels_embedding: int
    n_channels_projection: int
    n_heads: int = 1
    n_encoders: int = 1
    # Optional upper bound of the points per frustum that enter the encoder (the attention is exact for all points
    # otherwise; its compute grows quadratically with the points per frustum, its memory only linearly)
    max_points_per_frustum: int | None = None
    forward_expansion: int = 4
    dropout: float = 0.1
    # Recompute the activations of the encoder blocks in the backward pass (less memory, more compute)
    checkpointing: bool = False
    # Initialize the last layer of each residual branch with zeros, each block starts as the identity
    zero_init_residual: bool = True
    # Normalize the queries and keys before the dot product, bounds the attention logits
    qk_norm: bool = True
    # Reduce the enriched points by these symmetric functions (max, mean, std, skew) instead of the cross attention
    pooling: list[Literal["max", "mean", "std", "skew"]] | None = None
    # Rotary position encoding of the queries and keys of the self attention (per head, the first 2 x the number of
    # wavelengths channels): the attention between two points depends on their differences along these axes
    rope: list[ConfigRotaryAxis] | None = None
    # What the points attend to in each encoder block: their own frustum, or also its neighbors on the grid, e.g.
    # [frustum, neighbors, frustum]. None for the own frustum in all blocks
    attention_scope: list[Literal["frustum", "neighbors"]] | None = None
    # The frustums that the "neighbors" blocks attend to, as (row, column) offsets on the grid: the own one, (0, 0), and
    # with each offset its opposite, e.g. [[0, -1], [0, 0], [0, 1]] for the neighbors in azimuth. None for 3x3 frustums
    neighbor_offsets: list[tuple[int, int]] | None = None
    # The rotary position encoding of the "neighbors" blocks. Its axes must mean the same in every frustum, hence
    # input channels only ("azimuthal", "polar", "radial", "timestamp"), and the azimuthal wavelengths must divide the
    # full circle (2 pi / n). A wavelength of one frustum tells the position within a frustum, but not in which one: for
    # neighbors up to k frustums away along an angle, its longest wavelength must span at least 2 (k + 1) frustums
    rope_neighbors: list[ConfigRotaryAxis] | None = None
    # Number of learnable readout queries per polar row in the cross-attention reduction (> 1 preserves multiple
    # depth surfaces per frustum; output dimension is n_queries * n_channels_projection)
    n_queries: int = 1
