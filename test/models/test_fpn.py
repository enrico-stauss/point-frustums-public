import pytest
import torch

from point_frustums.config_dataclasses.fpn import ConfigFPNExtraLayer, ConfigFPNLayer
from point_frustums.models.necks.spherical_coos_fpn import FPN, BottleneckRangeImage, downsample_radial_map


def test_fpn_per_layer_expansion_sizes_and_gradients():
    """Ensure that per-layer expansion controls bottleneck output channels across FPN, depth-aware blocks and extra layers."""
    layers = {
        "l0": ConfigFPNLayer(
            n_blocks=2, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False, expansion=4
        ),
        "l1": ConfigFPNLayer(
            n_blocks=2, n_channels=16, downsampling_horizontal=True, downsampling_vertical=True, expansion=2
        ),
        "l2": ConfigFPNLayer(
            n_blocks=2, n_channels=16, downsampling_horizontal=True, downsampling_vertical=True, expansion=4
        ),
        "l3": ConfigFPNLayer(
            n_blocks=2, n_channels=32, downsampling_horizontal=True, downsampling_vertical=True, expansion=2
        ),
    }
    extra_layers = {"l4": ConfigFPNExtraLayer(downsampling_horizontal=True, downsampling_vertical=True)}
    fpn = FPN(
        n_channels_in=8,
        n_channels_out=16,
        layers=layers,
        extra_layers=extra_layers,
        upsampling_mode="aligned",
        depth_aware=True,
    )

    # Residual channel widths follow n_channels * expansion: [32, 32, 64, 64]
    expected_out = [32, 32, 64, 64]
    for idx, (name, exp_c) in enumerate(zip(("l0", "l1", "l2", "l3"), expected_out, strict=True)):
        first_block = fpn.up[idx][2]
        second_block = fpn.up[idx][5]
        assert first_block.conv3.out_channels == exp_c
        assert second_block.conv3.out_channels == exp_c
        assert fpn.lateral[idx][2].in_channels == exp_c
        assert fpn.depth_up[name].mlp[-1].out_channels == 2 * exp_c
    # Extra layer reads the expanded output of the last FPN layer (32 * 2 = 64)
    assert fpn.extra[0][1].in_channels == 64

    x = torch.randn(2, 8, 16, 32, requires_grad=True)
    r_map = torch.rand(2, 1, 16, 32) * 30.0 + 1.0
    radial_maps = downsample_radial_map(r_map, layers, extra_layers)
    out = fpn(x, radial_maps=radial_maps)
    assert set(out.keys()) == {"l0", "l1", "l2", "l3", "l4"}
    assert out["l0"].shape == (2, 16, 16, 32)
    assert out["l1"].shape == (2, 16, 8, 16)
    assert out["l2"].shape == (2, 16, 4, 8)
    assert out["l3"].shape == (2, 16, 2, 4)
    assert out["l4"].shape == (2, 16, 1, 2)
    sum(t.sum() for t in out.values()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Empty batch passes through cleanly without crashing
    empty_x = torch.zeros(0, 8, 16, 32)
    empty_r = downsample_radial_map(torch.zeros(0, 1, 16, 32), layers, extra_layers)
    empty_out = fpn(empty_x, radial_maps=empty_r)
    assert empty_out["l0"].shape == (0, 16, 16, 32)


def test_fpn_expansion_changes_parameter_count_and_defaults_to_four():
    """Ensure that a non-default expansion changes model size while omitting expansion keeps the default of 4."""
    default_layer = ConfigFPNLayer(
        n_blocks=2, n_channels=16, downsampling_horizontal=False, downsampling_vertical=False
    )
    assert default_layer.expansion == 4

    fpn_default = FPN(n_channels_in=16, n_channels_out=16, layers={"l0": default_layer})
    fpn_exp2 = FPN(
        n_channels_in=16,
        n_channels_out=16,
        layers={
            "l0": ConfigFPNLayer(
                n_blocks=2, n_channels=16, downsampling_horizontal=False, downsampling_vertical=False, expansion=2
            )
        },
    )
    n_default = sum(p.numel() for p in fpn_default.parameters())
    n_exp2 = sum(p.numel() for p in fpn_exp2.parameters())
    assert n_exp2 < n_default


def test_fpn_expansion_rejects_invalid_values():
    """Ensure that invalid expansion factors raise ValueError on both ConfigFPNLayer and BottleneckRangeImage."""
    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="expansion"):
            ConfigFPNLayer(
                n_blocks=1, n_channels=8, downsampling_horizontal=False, downsampling_vertical=False, expansion=bad
            )
        with pytest.raises(ValueError, match="expansion"):
            BottleneckRangeImage(inplanes=8, planes=8, expansion=bad)
