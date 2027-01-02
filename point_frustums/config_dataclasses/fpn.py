from dataclasses import dataclass


@dataclass(slots=True, kw_only=True)
class ConfigFPNLayer:
    n_blocks: int
    n_channels: int
    downsampling_horizontal: bool
    downsampling_vertical: bool
    expansion: int = 4

    def __post_init__(self):
        if not isinstance(self.expansion, int) or isinstance(self.expansion, bool) or self.expansion < 1:
            raise ValueError(f"expansion must be a positive integer, got {self.expansion}.")

    @property
    def stride(self):
        stride_horizontal, stride_vertical = 1, 1
        if self.downsampling_horizontal:
            stride_horizontal = 2
        if self.downsampling_vertical:
            stride_vertical = 2
        return stride_vertical, stride_horizontal


@dataclass(slots=True, kw_only=True)
class ConfigFPNExtraLayer:
    downsampling_horizontal: bool
    downsampling_vertical: bool

    @property
    def stride(self):
        stride_horizontal, stride_vertical = 1, 1
        if self.downsampling_horizontal:
            stride_horizontal = 2
        if self.downsampling_vertical:
            stride_vertical = 2
        return stride_vertical, stride_horizontal
