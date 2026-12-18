import torch
from point_frustums.geometry.quaternion import (
    apply_quaternion_to_quaternion,
    quaternion_from_spherical_coordinates,
    random_quaternions,
    quaternion_to_pitch,
    quaternion_to_rotation_matrix,
    quaternion_to_roll_pitch_yaw,
    quaternion_to_swing_twist,
    quaternion_yz_projection_angle,
    quaternion_zx_projection_angle,
    quaternion_xy_projection_angle,
    quaternion_and_axis_to_angle,
    rotate_2d,
    standardize_quaternion,
)
from point_frustums.geometry.rotation_matrix import (
    rz_from_yaw,
    rotation_matrix_to_quaternion,
    rotation_matrix_from_roll_pitch_yaw,
    rotation_matrix_from_axis_angle,
)


N = 1_000_000


def test_random_quaternion_generator():
    quaternions = random_quaternions(N)
    one = torch.tensor(1.0)
    assert torch.allclose(torch.linalg.vector_norm(quaternions, dim=-1), one)  # pylint: disable=not-callable


def test_quaternion_roll_pitch_yaw_decomposition():
    quaternions = random_quaternions(N)
    matrices = quaternion_to_rotation_matrix(quaternions)
    roll, pitch, yaw = quaternion_to_roll_pitch_yaw(quaternions)
    r_reconstructed = rotation_matrix_from_roll_pitch_yaw(roll, pitch, yaw)
    # TODO: The accuracy here is pretty poor
    assert torch.allclose(matrices, r_reconstructed, atol=1e-4, rtol=1e-4)

    r_z = rz_from_yaw(yaw)
    yaw_quat = rotation_matrix_to_quaternion(r_z)
    roll, pitch, yaw = quaternion_to_roll_pitch_yaw(yaw_quat)
    assert torch.allclose(pitch, torch.zeros_like(pitch))
    assert torch.allclose(roll, torch.zeros_like(roll))
    r_reconstructed = rotation_matrix_from_roll_pitch_yaw(roll, pitch, yaw)
    assert torch.allclose(r_z, r_reconstructed, atol=1e-6, rtol=1e-6)


def test_quaternion_projection_angle():
    theta = torch.pi * (torch.rand((N,)) - 0.5)
    phi = 2 * torch.pi * (torch.rand((N,)) - 0.5)
    zeros = torch.zeros_like(theta)
    # Case 1: Only z-rotation
    quaternions = quaternion_from_spherical_coordinates(zeros, phi)
    assert torch.allclose(phi, quaternion_xy_projection_angle(quaternions))
    assert torch.allclose(zeros, quaternion_zx_projection_angle(quaternions))
    assert torch.allclose(zeros, quaternion_yz_projection_angle(quaternions))

    xaxis = torch.tensor([1.0, 0, 0])
    yaxis = torch.tensor([0, 1.0, 0])
    zaxis = torch.tensor([0, 0, 1.0])

    # Case 2: Mixed rotation
    kwargs = {"atol": 1e-6, "rtol": 1e-6}
    quaternions = quaternion_from_spherical_coordinates(theta, phi)
    assert torch.allclose(
        quaternion_and_axis_to_angle(quaternions, zaxis), quaternion_xy_projection_angle(quaternions), **kwargs
    )
    assert torch.allclose(
        quaternion_and_axis_to_angle(quaternions, yaxis), quaternion_zx_projection_angle(quaternions), **kwargs
    )
    assert torch.allclose(
        quaternion_and_axis_to_angle(quaternions, xaxis), quaternion_yz_projection_angle(quaternions), **kwargs
    )


def test_rotate_2d():
    phi = torch.tensor([torch.pi / 4])
    x = torch.tensor([[1.0, 0.0]])
    result = rotate_2d(phi, x)
    expected = torch.tensor([[0.7071, 0.7071]])
    assert torch.allclose(result, expected, atol=1e-4)


def test_project_2d():
    phi = torch.tensor([torch.pi / 4])
    x = torch.tensor([[1.0, 0.0]])
    rotation_matrices = torch.stack(
        (
            phi.cos(),
            -phi.sin(),
            phi.sin(),
            phi.cos(),
        )
    ).reshape(2, 2, -1)

    expected = torch.einsum("ij,jki->ik", x, rotation_matrices).squeeze()
    result = rotate_2d(-phi, x)
    assert torch.allclose(result, expected, atol=1e-4)

    n = 1000
    phi = 2 * torch.pi * torch.rand((n,))
    zaxis = torch.tensor([[0, 0, 1.0]])
    x = 20 * torch.rand((n, 2))
    rotation_matrices = rotation_matrix_from_axis_angle(axis=zaxis, angle=phi)[:, :2, :2].movedim(0, -1)

    expected = torch.einsum("ij,jki->ik", x, rotation_matrices).squeeze()
    result = rotate_2d(-phi, x)
    assert torch.allclose(result, expected, atol=1e-4)


def test_standardize_quaternion_preserves_180_degree_rotations():
    """Ensure that standardize_quaternion preserves unit quaternions with w == 0 and flips w < 0."""
    q = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 2.0, 0.0, 0.0],
            [-0.5, 0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
        ]
    )
    out = standardize_quaternion(q)
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5, 0.5],
        ]
    )
    torch.testing.assert_close(out, expected)


def test_quaternion_to_pitch_bounds_arcsin_input():
    """Ensure that quaternion_to_pitch bounds slight floating-point overshoot instead of returning NaN."""
    s = 0.7071068  # 2 * s * s == 1.0000001 in float32
    q = torch.tensor([[s, 0.0, s, 0.0], [s, 0.0, -s, 0.0]], dtype=torch.float32)
    pitch = quaternion_to_pitch(q)
    assert torch.isfinite(pitch).all()
    torch.testing.assert_close(pitch, torch.tensor([torch.pi / 2, -torch.pi / 2], dtype=torch.float32))


def test_apply_quaternion_to_quaternion_preserves_singleton_batch_dims():
    """Ensure that apply_quaternion_to_quaternion does not collapse leading singleton dimensions."""
    q1 = torch.tensor([[[0.70710678, 0.0, 0.0, 0.70710678]], [[0.70710678, 0.70710678, 0.0, 0.0]]])
    q2 = torch.tensor([[[0.70710678, 0.0, 0.70710678, 0.0]], [[0.70710678, 0.0, 0.0, 0.70710678]]])
    product = apply_quaternion_to_quaternion(q1, q2)
    assert product.shape == (2, 1, 4)
    expected_rot = quaternion_to_rotation_matrix(q1) @ quaternion_to_rotation_matrix(q2)
    torch.testing.assert_close(quaternion_to_rotation_matrix(product), expected_rot, atol=1e-5, rtol=1e-5)

    broadcasted = apply_quaternion_to_quaternion(q1[:1], q2)
    assert broadcasted.shape == (2, 1, 4)
    expected_broadcast = quaternion_to_rotation_matrix(q1[:1]) @ quaternion_to_rotation_matrix(q2)
    torch.testing.assert_close(quaternion_to_rotation_matrix(broadcasted), expected_broadcast, atol=1e-5, rtol=1e-5)

    single = apply_quaternion_to_quaternion(q1[0, 0], q2[0, 0])
    assert single.shape == (4,)
    torch.testing.assert_close(single, product[0, 0])


def test_swing_twist_with_zero_twist_component():
    """Ensure that swing-twist decomposition produces unit identity twist when rotation has zero twist about axis."""
    zaxis = torch.tensor([0.0, 0.0, 1.0])
    # Identity and pure 90-degree rotation around x-axis both have zero twist about z-axis
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.70710678, 0.70710678, 0.0, 0.0]])
    swing, twist = quaternion_to_swing_twist(q, zaxis)
    expected_twist = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(twist, expected_twist, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(swing, q, atol=1e-6, rtol=1e-6)


def test_quaternion_xy_projection_angle_at_180_degrees():
    """Ensure that quaternion_xy_projection_angle returns +-pi rather than 0 for exact 180-degree z-rotations."""
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]])
    angles = quaternion_xy_projection_angle(q)
    torch.testing.assert_close(angles, torch.tensor([torch.pi, -torch.pi]))
