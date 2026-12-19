import pytest
import torch

from point_frustums.ops.spherical_coos_convolutions import Conv2dSpherical, UpsampleSpherical


def test_strided_convolution_is_centered_on_every_stride_th_node():
    conv = Conv2dSpherical(1, 1, kernel_size=3, stride=2, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 1, 1] = 1.0  # identity at the kernel center
    x = torch.randn(1, 1, 8, 12)
    torch.testing.assert_close(conv(x), x[..., ::2, ::2])


def test_upsampling_inverts_the_strided_sampling_of_linear_signals():
    rows, cols = torch.meshgrid(torch.arange(8.0), torch.arange(12.0), indexing="ij")
    x = (2.0 * rows + 3.0 * cols)[None, None]
    up = UpsampleSpherical((2, 2))(x[..., ::2, ::2])
    assert up.shape == x.shape
    # Exact where the interpolation does not wrap (last column) or repeat (last row)
    torch.testing.assert_close(up[..., :-1, :-1], x[..., :-1, :-1])


def test_upsampling_is_circular_in_azimuth_and_replicates_in_polar_direction():
    x = torch.tensor([[[[0.0, 2.0, 4.0], [10.0, 12.0, 14.0]]]])
    up = UpsampleSpherical((2, 2))(x)
    # The last column is interpolated between the last and the first node
    torch.testing.assert_close(up[0, 0, 0], torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 2.0]))
    # The last row repeats the last input row
    torch.testing.assert_close(up[0, 0, 3], up[0, 0, 2])


def test_non_square_kernels_keep_the_featuremap_size():
    x = torch.randn(1, 1, 8, 12)
    assert Conv2dSpherical(1, 1, kernel_size=(1, 5))(x).shape == x.shape
    assert Conv2dSpherical(1, 1, kernel_size=(3, 1))(x).shape == x.shape


def test_conv2d_spherical_circular_horizontal_and_zero_vertical_padding():
    """Ensure that Conv2dSpherical wraps horizontally (azimuth) and zero-pads vertically (polar)."""
    x = torch.arange(1.0, 13.0).view(1, 1, 3, 4)
    # Horizontal left-neighbor shift: weight[0, 0, 0, 0] = 1 reads col (j - 1) mod W
    conv_h = Conv2dSpherical(1, 1, kernel_size=(1, 3), bias=False)
    with torch.no_grad():
        conv_h.weight.zero_()
        conv_h.weight[0, 0, 0, 0] = 1.0
    torch.testing.assert_close(conv_h(x), x.roll(shifts=1, dims=-1))

    # Vertical top-neighbor shift: weight[0, 0, 0, 0] = 1 reads row (i - 1), zero-padded at row 0
    conv_v = Conv2dSpherical(1, 1, kernel_size=(3, 1), bias=False)
    with torch.no_grad():
        conv_v.weight.zero_()
        conv_v.weight[0, 0, 0, 0] = 1.0
    expected_v = torch.zeros_like(x)
    expected_v[:, :, 1:, :] = x[:, :, :-1, :]
    torch.testing.assert_close(conv_v(x), expected_v)


@pytest.mark.parametrize("dilation", [2, (1, 2), (2, 3)])
def test_conv2d_spherical_dilation_padding_preserves_shape_and_wraps(dilation):
    """Ensure that Conv2dSpherical accounts for dilation in horizontal circular and vertical zero padding."""
    x = torch.arange(1.0, 65.0).view(1, 1, 8, 8)
    conv = Conv2dSpherical(1, 1, kernel_size=3, dilation=dilation, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 1, 1] = 1.0
    out = conv(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out, x)

    # Check dilated horizontal wrap (reads col j - d_w mod W)
    d_w = dilation if isinstance(dilation, int) else dilation[1]
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 1, 0] = 1.0
    torch.testing.assert_close(conv(x), x.roll(shifts=d_w, dims=-1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kernel_size": 3, "padding": 1},
        {"kernel_size": 3, "padding": (0, 1)},
        {"kernel_size": 2},
        {"kernel_size": (3, 4)},
        {"kernel_size": (4, 3)},
    ],
)
def test_conv2d_spherical_rejects_invalid_padding_and_even_kernels(kwargs):
    """Ensure that Conv2dSpherical raises ValueError for non-zero padding or even kernel sizes."""
    with pytest.raises(ValueError):
        Conv2dSpherical(1, 1, **kwargs)
