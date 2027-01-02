import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models.resnet import Bottleneck, conv1x1

from point_frustums.config_dataclasses.fpn import ConfigFPNExtraLayer, ConfigFPNLayer
from point_frustums.models.drop_path import DropPath
from point_frustums.ops.spherical_coos_convolutions import Conv2dSpherical, UpsampleSpherical


def _spherical_masked_min_pool3x3(radial_map: Tensor, stride: tuple[int, int] = (1, 1)) -> Tensor:
    """
    3x3 minimum pooling over valid (> 0) entries with circular azimuth padding and +inf polar padding, aligned with
    Conv2dSpherical (node k centered on s * k). Cells with no valid neighbor in the 3x3 window stay 0.0.
    """
    sentinel = 1e6
    masked = torch.where(radial_map > 0, radial_map, torch.full_like(radial_map, sentinel))
    padded = F.pad(masked, (1, 1, 0, 0), mode="circular")  # pylint: disable=not-callable
    padded = F.pad(padded, (0, 0, 1, 1), mode="constant", value=sentinel)  # pylint: disable=not-callable
    pooled = -F.max_pool2d(-padded, kernel_size=3, stride=stride)  # pylint: disable=not-callable
    return torch.where(pooled < sentinel * 0.5, pooled, torch.zeros_like(pooled))


def fill_radial_map(radial_map: Tensor, steps: int = 2) -> Tensor:
    """Fill empty (<= 0) frustums from the minimum valid depth in their 3x3 circular-azimuth neighborhood."""
    filled = radial_map
    for _ in range(steps):
        nbr_min = _spherical_masked_min_pool3x3(filled, stride=(1, 1))
        filled = torch.where(filled > 0, filled, nbr_min)
    return filled


def downsample_radial_map(
    radial_map: Tensor,
    layers: dict[str, ConfigFPNLayer],
    extra_layers: dict[str, ConfigFPNExtraLayer] | None = None,
) -> dict[str, Tensor]:
    """Build per-FPN-level radial maps aligned with each layer's Conv2dSpherical stride."""
    maps: dict[str, Tensor] = {}
    cur = radial_map
    for name, layer in sorted(layers.items()):
        if layer.stride != (1, 1):
            cur = _spherical_masked_min_pool3x3(cur, stride=layer.stride)
        maps[name] = cur
    for name, layer in sorted((extra_layers or {}).items()):
        cur = _spherical_masked_min_pool3x3(cur, stride=layer.stride)
        maps[name] = cur
    return maps


def _relative_depth_features(radial_map: Tensor) -> Tensor:
    """
    Extract 3x3 spherical relative depth features [B, 18, H, W]:
      - 9 channels: sign(r_nbr - r_c) * log1p(|r_nbr - r_c|) where both center and neighbor are valid (> 0), else 0
      - 9 channels: binary validity mask of each 3x3 neighbor (r_nbr > 0)
    """
    batch, _, height, width = radial_map.shape
    padded = F.pad(radial_map, (1, 1, 0, 0), mode="circular")  # pylint: disable=not-callable
    padded = F.pad(padded, (0, 0, 1, 1), mode="constant", value=0.0)  # pylint: disable=not-callable
    nbr = F.unfold(padded, kernel_size=3).view(batch, 9, height, width)  # pylint: disable=not-callable
    valid_c = radial_map > 0
    valid_nbr = nbr > 0
    both_valid = valid_c & valid_nbr
    diff = nbr - radial_map
    signed_log = torch.where(both_valid, torch.sign(diff) * torch.log1p(diff.abs()), torch.zeros_like(diff))
    return torch.cat((signed_log, valid_nbr.to(radial_map.dtype)), dim=1)


class DepthContextBlock(nn.Module):
    """
    Lightweight FiLM modulation conditioned on the 3x3 relative depth neighborhood. Zero-initialized so the block
    starts as an exact identity.
    """

    def __init__(self, n_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(18, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 2 * n_channels, kernel_size=1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: Tensor, radial_map: Tensor) -> Tensor:
        depth_feats = _relative_depth_features(radial_map).to(x.dtype)
        gamma, beta = self.mlp(depth_feats).chunk(2, dim=1)
        return x * (1.0 + gamma) + beta


class DepthMetaKernel(nn.Module):
    """
    RangeDet-style 3x3 depth-gated spatial aggregation at the FPN entry. Weights the 9 spherical neighbors using a
    softmax MLP over relative depth and validity, using shifted slices (low memory) and a zero-initialized output
    projection so the module starts as an exact identity.
    """

    def __init__(self, n_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.weight_mlp = nn.Sequential(
            nn.Conv2d(18, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 9, kernel_size=1),
        )
        self.value_proj = nn.Conv2d(n_channels, n_channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(n_channels, n_channels, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=n_channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: Tensor, radial_map: Tensor) -> Tensor:
        depth_feats = _relative_depth_features(radial_map).to(x.dtype)
        weights = torch.softmax(self.weight_mlp(depth_feats), dim=1)  # [B, 9, H, W]
        val = self.value_proj(self.norm(x))
        padded = F.pad(val, (1, 1, 0, 0), mode="circular")  # pylint: disable=not-callable
        padded = F.pad(padded, (0, 0, 1, 1), mode="constant", value=0.0)  # pylint: disable=not-callable
        _, _, height, width = val.shape
        agg = torch.zeros_like(val)
        k = 0
        for dy in range(3):
            for dx in range(3):
                agg = agg + weights[:, k : k + 1] * padded[:, :, dy : dy + height, dx : dx + width]
                k += 1
        return x + self.out_proj(agg)


class BottleneckRangeImage(Bottleneck):
    """
    Modifies the standard Bottleneck block to use range image padding with the 3x3 convolution
    """

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        expansion: int = 4,
        drop_path: float = 0.0,
        **kwargs,
    ):
        """
        Overwrite the conv2 attribute to a custom convolution with circular padding along the azimuthal (horizontal)
        dimension and zero-padding along the polar (vertical) dimension.
        :param planes:
        :param stride:
        :param groups:
        :param base_width:
        :param dilation:
        :param expansion: Channel expansion factor for the 1x1 output projection (conv3/bn3)
        :param drop_path: Stochastic depth rate on the residual branch before addition
        :param kwargs:
        """
        # Must be set before super().__init__(), which sizes conv3/bn3 using self.expansion
        self.expansion = expansion
        super().__init__(
            inplanes=inplanes,
            planes=planes,
            stride=stride,
            groups=groups,
            base_width=base_width,
            dilation=dilation,
            **kwargs,
        )
        width = int(planes * (base_width / 64.0)) * groups
        self.conv2 = Conv2dSpherical(
            in_channels=width,
            out_channels=width,
            kernel_size=3,
            stride=stride,
            groups=groups,
            dilation=dilation,
            bias=False,
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        # Mirrors torchvision.models.resnet.Bottleneck.forward to insert drop_path before the residual addition
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(identity + self.drop_path(out))


class FPN(nn.Module):
    block = BottleneckRangeImage

    @staticmethod
    def norm_layer(num_channels):
        return nn.GroupNorm(num_groups=8, num_channels=num_channels)

    def __init__(
        self,
        n_channels_in: int,
        n_channels_out: int,
        layers: dict[str, ConfigFPNLayer],
        extra_layers: dict[str, ConfigFPNExtraLayer] | None = None,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        upsampling_mode: str = "bilinear",
        depth_aware: bool = False,
    ):
        super().__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.dropout = dropout
        self.drop_path = drop_path
        self.post_drop_path = DropPath(drop_path)
        self.upsampling_mode = upsampling_mode
        self.depth_aware = depth_aware
        self.layers = dict(sorted(layers.items()))
        self.names_layers = tuple(self.layers.keys())
        self.names_layers_reversed = tuple(reversed(self.names_layers))
        self.first_layer, self.last_layer = self.names_layers[0], self.names_layers[-1]
        self.extra_layers = dict(sorted(extra_layers.items())) if extra_layers is not None else {}
        self.names_extra_layers = tuple(self.extra_layers.keys())

        self.strides = {}
        self.up, self.lateral, self.down, self.post = self.build_layers()
        self.extra, self.extra_post = self.build_extra_layers()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if self.depth_aware:
            self.depth_meta = DepthMetaKernel(n_channels_in)
            self.depth_up = nn.ModuleDict(
                {name: DepthContextBlock(layer.n_channels * layer.expansion) for name, layer in self.layers.items()}
            )
            self.depth_post = nn.ModuleDict(
                {name: DepthContextBlock(n_channels_out) for name in self.names_layers[:-1]}
            )
        else:
            self.depth_meta = None
            self.depth_up = None
            self.depth_post = None

    def _get_first_block(self, n_channels_in, n_channels, stride, expansion: int):
        """
        The first block of each layer optionally performs downsampling.
        - If the layer is configured with a stride > 1
        - Or if the number of input channels is not equal to the number of output channels (expanded working planes)
        """
        n_channels_out = n_channels * expansion
        downsample = None
        if stride != 1 or n_channels_in != n_channels_out:
            downsample = nn.Sequential(
                conv1x1(n_channels_in, n_channels_out, stride),
                self.norm_layer(num_channels=n_channels_out),
            )
        block = self.block(
            inplanes=n_channels_in,
            planes=n_channels,
            stride=stride,
            downsample=downsample,
            norm_layer=self.norm_layer,
            expansion=expansion,
            drop_path=self.drop_path,
        )
        return block

    def build_layers(self) -> tuple[nn.ModuleList, nn.ModuleList, nn.ModuleList, nn.ModuleList]:
        """Build the layers of the FPN.
        A FPN layer consists of several components:
            1. The top-down path is made up of a series of blocks (the first sets the size and dimension for the layer)
            2. The bottom-up path is made up of a simple upsampling layer
            3. The lateral connection maps the output of the bottom-up to the output dimension
            4. The post step applies a 3x3 convolution to the sum of (bottom-up[i] + top_down[i]) to mitigate artifacts
        and the procedure is:
        1. Evaluate entire bottom-up path and the lateral connection and store each output in the results dictionary
        2. Propagate from the highest level down to evaluate the top-down path, at each layer add to the results and
           apply the post-step

        Dropout is applied throughout the network:
        - Geometric 2d dropout before every block in the bottom-up path (and before the conv of extra layers)
        - Standard dropout is applied in the beginning of the lateral connection
        - Geometric 2d dropout before the post layer
        :return:
        """
        n_channels_in = self.n_channels_in

        up, lateral, down, post = {}, {}, {}, {}
        prev = None
        for name, layer in self.layers.items():
            self.strides[name] = (
                layer.stride[0] * self.strides.get(prev, (1, 1))[0],
                layer.stride[1] * self.strides.get(prev, (1, 1))[1],
            )
            n_channels_out = layer.n_channels * layer.expansion
            # Step 1: The first block of each layer is a special case as it optionally performs the downsampling
            up[name] = nn.Sequential()
            up[name].append(nn.Dropout2d(self.dropout))
            up[name].append(self.norm_layer(num_channels=n_channels_in))
            up[name].append(self._get_first_block(n_channels_in, layer.n_channels, layer.stride, layer.expansion))
            # Step 2: Add the remaining blocks (no stride/downsampling)
            for _ in range(1, layer.n_blocks):
                up[name].append(nn.Dropout2d(self.dropout))
                up[name].append(self.norm_layer(num_channels=n_channels_out))
                up[name].append(
                    self.block(
                        n_channels_out,
                        layer.n_channels,
                        norm_layer=self.norm_layer,
                        expansion=layer.expansion,
                        drop_path=self.drop_path,
                    )
                )

            # Step 3: Build the lateral connection (Conv2D) and the top-down-path upsampling layer (interpolate)
            lateral[name] = nn.Sequential(
                nn.Dropout(self.dropout),
                self.norm_layer(num_channels=n_channels_out),
                conv1x1(n_channels_out, self.n_channels_out),
                self.norm_layer(num_channels=self.n_channels_out),
            )
            n_channels_in = n_channels_out

            if prev is not None:
                # Delay initialization of the bottom-up pathway by one layer as it is dependent on the specification of
                # the consecutive layer
                if self.upsampling_mode == "aligned":
                    # Consistent with the sampling positions of the strided convolutions (see UpsampleSpherical)
                    down[prev] = UpsampleSpherical(scale_factor=layer.stride)
                else:
                    down[prev] = nn.Upsample(scale_factor=layer.stride, mode=self.upsampling_mode)
                post[prev] = nn.Sequential(
                    nn.Dropout2d(self.dropout),
                    self.norm_layer(num_channels=self.n_channels_out),
                    Conv2dSpherical(self.n_channels_out, self.n_channels_out, kernel_size=3, bias=False),
                    self.norm_layer(num_channels=self.n_channels_out),
                )
            prev = name

        up = nn.ModuleList([up[layer] for layer in self.names_layers])
        lateral = nn.ModuleList([lateral[layer] for layer in self.names_layers])
        down = nn.ModuleList([down[layer] for layer in self.names_layers_reversed if layer in down])
        post = nn.ModuleList([post[layer] for layer in self.names_layers_reversed if layer in post])

        return up, lateral, down, post

    def build_extra_layers(self) -> tuple[nn.ModuleList, nn.ModuleList]:
        prev = list(self.strides.keys())[-1]
        extra_layers = nn.ModuleList()
        extra_layers_post = nn.ModuleList()
        last_layer = self.layers[self.last_layer]
        n_channels_in = last_layer.n_channels * last_layer.expansion
        for name, layer in self.extra_layers.items():
            self.strides[name] = (layer.stride[0] * self.strides[prev][0], layer.stride[1] * self.strides[prev][1])
            extra_layers.append(
                nn.Sequential(
                    nn.Dropout(self.dropout),
                    Conv2dSpherical(n_channels_in, n_channels_in, kernel_size=3, stride=layer.stride),
                    self.norm_layer(num_channels=n_channels_in),
                )
            )
            extra_layers_post.append(
                nn.Sequential(
                    nn.Dropout2d(self.dropout),
                    Conv2dSpherical(n_channels_in, self.n_channels_out, kernel_size=3, bias=False),
                    self.norm_layer(num_channels=self.n_channels_out),
                )
            )
            prev = name
        return extra_layers, extra_layers_post

    def forward(
        self, input: torch.Tensor, radial_maps: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Forward pass of the FPN"""
        results = {}
        use_depth = self.depth_aware and radial_maps is not None

        if use_depth:
            input = self.depth_meta(input, radial_maps[self.first_layer])

        # Walk through the bottom-up path and directly apply the lateral FC layer
        for layer, up, lateral in zip(self.names_layers, self.up, self.lateral):
            input = up(input)
            if use_depth:
                input = self.depth_up[layer](input, radial_maps[layer])
            results[layer] = lateral(input)

        # Evaluate extra layers, building on the result of the last bottom-up layer
        for layer, extra, extra_post in zip(self.names_extra_layers, self.extra, self.extra_post):
            input = extra(input)
            results[layer] = extra_post(input)

        # Walk through the top-down path, add the up-sampled featuremaps to the intermediate result, apply the FC layer
        input = results[self.names_layers_reversed[0]]
        for layer, down, post in zip(self.names_layers_reversed[1:], self.down, self.post):
            results[layer] += down(input)
            input = results[layer]
            results[layer] = self.post_drop_path(post(results[layer])) + results[layer]
            if use_depth:
                results[layer] = self.depth_post[layer](results[layer], radial_maps[layer])

        return results
