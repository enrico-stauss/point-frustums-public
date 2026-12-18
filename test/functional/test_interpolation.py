import numpy as np
import torch

from point_frustums.functional.interpolation import interpolate_to_support


def test_interpolate_support_all_below_x_min():
    """Ensure that support points entirely below x.min() receive left padding without raising IndexError."""
    x = torch.tensor([2.0, 4.0, 6.0])
    y = torch.tensor([10.0, 20.0, 30.0])
    support = torch.tensor([0.0, 0.5, 1.0])

    result_default = interpolate_to_support(x, y, support)
    expected_default = torch.tensor(np.interp(support.numpy(), x.numpy(), y.numpy()), dtype=support.dtype)
    torch.testing.assert_close(result_default, expected_default)

    result_left = interpolate_to_support(x, y, support, left=-1.0)
    expected_left = torch.tensor(np.interp(support.numpy(), x.numpy(), y.numpy(), left=-1.0), dtype=support.dtype)
    torch.testing.assert_close(result_left, expected_left)


def test_interpolate_support_all_above_x_max():
    """Ensure that support points entirely above x.max() receive right padding without raising IndexError."""
    x = torch.tensor([0.0, 1.0, 2.0])
    y = torch.tensor([10.0, 20.0, 30.0])
    support = torch.tensor([3.0, 4.0, 5.0])

    result_default = interpolate_to_support(x, y, support)
    expected_default = torch.tensor(np.interp(support.numpy(), x.numpy(), y.numpy()), dtype=support.dtype)
    torch.testing.assert_close(result_default, expected_default)

    result_right = interpolate_to_support(x, y, support, right=0.0)
    expected_right = torch.tensor(np.interp(support.numpy(), x.numpy(), y.numpy(), right=0.0), dtype=support.dtype)
    torch.testing.assert_close(result_right, expected_right)


def test_interpolate_support_straddling_with_no_interior_points():
    """Ensure that support points straddling x with none inside [x.min(), x.max()] pad both sides."""
    x = torch.tensor([1.0, 2.0])
    y = torch.tensor([5.0, 15.0])
    support = torch.tensor([0.0, 0.5, 3.0, 4.0])

    result = interpolate_to_support(x, y, support, left=-2.0, right=99.0)
    expected = torch.tensor(
        np.interp(support.numpy(), x.numpy(), y.numpy(), left=-2.0, right=99.0), dtype=support.dtype
    )
    torch.testing.assert_close(result, expected)


def test_interpolate_decreasing_all_out_of_range():
    """Ensure that decreasing-order interpolation handles all-out-of-range support points like flipped numpy.interp."""
    x = torch.tensor([0.8, 0.5, 0.3])
    y = torch.tensor([0.1, 0.4, 0.9])

    support_low = torch.tensor([0.2, 0.1, 0.0])
    result_low = interpolate_to_support(x, y, support_low, order="decreasing")
    expected_low = torch.tensor(
        np.interp(support_low.numpy()[::-1], x.numpy()[::-1], y.numpy()[::-1])[::-1].copy(), dtype=support_low.dtype
    )
    torch.testing.assert_close(result_low, expected_low)

    support_high = torch.tensor([1.0, 0.95, 0.9])
    result_high = interpolate_to_support(x, y, support_high, left=7.0, right=3.0, order="decreasing")
    expected_high = torch.tensor(
        np.interp(support_high.numpy()[::-1], x.numpy()[::-1], y.numpy()[::-1], left=3.0, right=7.0)[::-1].copy(),
        dtype=support_high.dtype,
    )
    torch.testing.assert_close(result_high, expected_high)


def test_interpolate_matches_numpy_interior_edges_and_empty():
    """Ensure that interior interpolation, duplicate x values, and empty inputs match numpy.interp semantics."""
    x = torch.tensor([0.2, 0.5, 0.5, 0.8])
    y = torch.tensor([1.0, 0.8, 0.6, 0.4])
    support = torch.linspace(0.0, 1.0, 11)

    result = interpolate_to_support(x, y, support, right=0.0)
    expected = torch.tensor(np.interp(support.numpy(), x.numpy(), y.numpy(), right=0.0), dtype=support.dtype)
    torch.testing.assert_close(result, expected)

    empty_x = interpolate_to_support(torch.tensor([]), torch.tensor([]), support)
    torch.testing.assert_close(empty_x, torch.zeros_like(support))

    empty_support = interpolate_to_support(x, y, torch.tensor([]))
    assert empty_support.shape == (0,)
