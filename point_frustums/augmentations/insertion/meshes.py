"""
Simple parametric 3D models of the detection classes, built from a few primitives (boxes, tapered blocks, cylinders,
cones, spheres) in metres. Each builder takes the box size (w, length, h) drawn from the data and returns a triangle mesh in
the box frame: x is the length (front at +x), y the width, z up, origin at the box centre. The look is deliberately
simple; what matters for the lidar is the silhouette and the surfaces the beams hit.

`build(cls, wlh, rng, attribute)` returns the mesh and its box: the mesh is scaled towards the requested size (per
axis, within [0.8, 1.25], so shapes stay plausible) and the box is the requested size where the mesh is smaller (a
standing pedestrian is thinner than the slack boxes annotators draw), else the mesh's extent. The mesh never sticks out
of its box, is centred in it horizontally and stands on its floor.

Each face has a material (see returns.py for how the lidar sees it): PAINT (the class's own surface), DARK (tyres),
GLASS (windows) and RETRO (retroreflectors: number plates, lamps, the collar of a cone).
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

PAINT, DARK, GLASS, RETRO = 0, 1, 2, 3


class Mesh(NamedTuple):
    vertices: np.ndarray  # [V, 3] float64
    faces: np.ndarray  # [F, 3] int64, counter-clockwise seen from outside
    # [P, 4] the primitives the mesh is made of: (first face, end face, first vertex, end vertex), for culling
    parts: np.ndarray | None = None
    materials: np.ndarray | None = None  # [F] int8, PAINT where None

    @property
    def face_materials(self) -> np.ndarray:
        if self.materials is None:
            return np.full(len(self.faces), PAINT, np.int8)
        return self.materials

    @property
    def part_ranges(self) -> np.ndarray:
        if self.parts is None:
            return np.array([[0, len(self.faces), 0, len(self.vertices)]])
        return self.parts

    @property
    def triangles(self) -> np.ndarray:
        """[F, 3, 3]"""
        return self.vertices[self.faces]

    def transformed(self, rotation: np.ndarray, translation: np.ndarray) -> Mesh:
        return self._replace(vertices=self.vertices @ rotation.T + translation)

    def with_material(self, material: int, faces=None) -> Mesh:
        """The mesh with the material on the given faces (all by default)."""
        materials = self.face_materials.copy()
        materials[slice(None) if faces is None else faces] = material
        return self._replace(materials=materials)


def merge(meshes: list[Mesh]) -> Mesh:
    vertices, faces, parts, materials, v_offset, f_offset = [], [], [], [], 0, 0
    for m in meshes:
        vertices.append(m.vertices)
        faces.append(m.faces + v_offset)
        parts.append(m.part_ranges + [f_offset, f_offset, v_offset, v_offset])
        materials.append(m.face_materials)
        v_offset += len(m.vertices)
        f_offset += len(m.faces)
    return Mesh(np.concatenate(vertices), np.concatenate(faces), np.concatenate(parts), np.concatenate(materials))


# The 12 triangles of a hexahedron with the vertices 0-3 at the bottom and 4-7 at the top (both counter-clockwise from
#   above, vertex i + 4 above vertex i)
_HEXA_FACES = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ]
)  # fmt: skip
# The faces of a block (bottom corners (x0, y0), (x1, y0), (x1, y1), (x0, y1))
HEXA_BOTTOM, HEXA_TOP, HEXA_RIGHT, HEXA_FRONT, HEXA_LEFT, HEXA_REAR = (slice(i, i + 2) for i in range(0, 12, 2))
HEXA_SIDES = slice(4, 12)


def hexa(bottom: np.ndarray, top: np.ndarray) -> Mesh:
    """A block from its 4 bottom and 4 top corners (each counter-clockwise from above)."""
    return Mesh(np.concatenate([bottom, top]).astype(np.float64), _HEXA_FACES.copy())


def block(x: tuple, y: tuple, z: tuple, taper_x: tuple = (0.0, 0.0), taper_y: float = 0.0) -> Mesh:
    """
    An axis-aligned block [x0, x1] x [y0, y1] x [z0, z1], optionally tapered: the top face is moved in by taper_x
    (rear, front) along x and by taper_y on both sides along y (a windscreen, a cabin, a jersey barrier).
    """
    (x0, x1), (y0, y1), (z0, z1) = x, y, z
    bottom = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]])
    tx0, tx1 = x0 + taper_x[0], x1 - taper_x[1]
    ty0, ty1 = y0 + taper_y, y1 - taper_y
    top = np.array([[tx0, ty0, z1], [tx1, ty0, z1], [tx1, ty1, z1], [tx0, ty1, z1]])
    return hexa(bottom, top)


def tube(a, b, thickness: float) -> Mesh:
    """A thin square bar from point a to point b."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    axis = b - a
    length = np.linalg.norm(axis)
    axis = axis / length
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    r = thickness / 2
    ring = np.array([-u - v, u - v, u + v, -u + v]) * r
    return hexa(a + ring, b + ring)


def cylinder(center, radius: float, half_width: float, axis: int = 1, n: int = 10, radius_top: float | None = None):
    """
    A closed cylinder (or a frustum of a cone if radius_top is given) around the axis (0: x, 1: y, 2: z) through the
    center, from center - half_width to center + half_width along the axis.
    """
    radius_top = radius if radius_top is None else radius_top
    angle = 2 * np.pi * np.arange(n) / n
    c, s = np.cos(angle), np.sin(angle)
    others = [i for i in range(3) if i != axis]
    rings = []
    for offset, r in ((-half_width, radius), (half_width, radius_top)):
        ring = np.zeros((n, 3))
        ring[:, axis] = offset
        ring[:, others[0]] = r * c
        ring[:, others[1]] = r * s
        rings.append(ring)
    vertices = np.concatenate(rings + [np.array([[0.0, 0.0, 0.0]] * 2)])
    vertices[-2, axis], vertices[-1, axis] = -half_width, half_width
    vertices += np.asarray(center, np.float64)
    i = np.arange(n)
    j = (i + 1) % n
    side = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)])
    caps = np.concatenate([np.stack([np.full(n, 2 * n), j, i], 1), np.stack([np.full(n, 2 * n + 1), i + n, j + n], 1)])
    return Mesh(vertices, np.concatenate([side, caps]))


def sphere(center, radius, n_lat: int = 5, n_lon: int = 8) -> Mesh:
    """A low-poly (UV) sphere or, with a radius per axis, an ellipsoid."""
    radius = np.broadcast_to(np.asarray(radius, np.float64), (3,))
    lat = np.pi * np.arange(1, n_lat) / n_lat
    lon = 2 * np.pi * np.arange(n_lon) / n_lon
    ring = np.stack(
        [np.sin(lat)[:, None] * np.cos(lon), np.sin(lat)[:, None] * np.sin(lon), np.cos(lat)[:, None] + 0 * lon], -1
    ).reshape(-1, 3)
    vertices = np.concatenate([[[0, 0, 1]], ring, [[0, 0, -1]]]) * radius + np.asarray(center, np.float64)
    faces, south = [], len(vertices) - 1
    for k in range(n_lon):
        k1 = (k + 1) % n_lon
        faces.append([0, 1 + k, 1 + k1])
        last = 1 + (n_lat - 2) * n_lon
        faces.append([south, last + k1, last + k])
        for r in range(n_lat - 2):
            a, b = 1 + r * n_lon + k, 1 + r * n_lon + k1
            faces += [[a, a + n_lon, b], [b, a + n_lon, b + n_lon]]
    return Mesh(vertices, np.array(faces))


def _wheels(xs, y_half: float, radius: float, half_width: float, z: float) -> list[Mesh]:
    return [cylinder((x, side * y_half, z), radius, half_width).with_material(DARK) for x in xs for side in (-1, 1)]


def _patch(x: float, y: tuple, z: tuple, facing: int, depth: float = 0.03) -> Mesh:
    """A thin retroreflective patch on a face at x (facing +1: front, -1: rear), standing out of it by 1 cm."""
    x0, x1 = (x - depth, x + 0.01) if facing > 0 else (x - 0.01, x + depth)
    return block((x0, x1), y, z).with_material(RETRO)


def _plate_and_lamps(x: float, w: float, z_plate: float, z_lamps: float, facing: int, lamp_width: float = 0.2):
    """A number plate in the middle and a lamp at each side of a front or rear face at x."""
    lamps = [
        _patch(x, (side * (w / 2 - 0.08) - lamp_width / 2, side * (w / 2 - 0.08) + lamp_width / 2), (z_lamps - 0.06, z_lamps + 0.06), facing)
        for side in (-1, 1)
    ]  # fmt: skip
    return [_patch(x, (-0.26, 0.26), (z_plate - 0.06, z_plate + 0.06), facing), *lamps]


def car(w, length, h, rng, attribute=None) -> Mesh:
    r = float(np.clip(0.2 * h, 0.28, 0.36))
    zb = -h / 2
    clearance = rng.uniform(0.12, 0.2)
    belt = zb + rng.uniform(0.45, 0.58) * h
    body = block(
        (-length / 2, length / 2),
        (-w / 2, w / 2),
        (zb + clearance, belt),
        taper_x=(0.05 * length, rng.uniform(0.05, 0.12) * length),
    )
    rear = -length / 2 + rng.uniform(0.04, 0.25) * length  # a hatchback or SUV has its cabin at the very back
    front = rear + rng.uniform(0.5, 0.62) * length
    span = front - rear
    cabin = block(
        (rear, front), (-w / 2 + 0.05, w / 2 - 0.05), (belt, h / 2),
        taper_x=(rng.uniform(0.05, 0.2) * span, rng.uniform(0.25, 0.35) * span), taper_y=0.12,
    )  # fmt: skip
    cabin = cabin.with_material(GLASS, HEXA_SIDES)
    axle = length / 2 - rng.uniform(0.17, 0.22) * length
    # The body's ends lean in towards the belt: the face's x at a height
    body_z0, taper_rear, taper_front = (
        zb + clearance,
        body.vertices[4, 0] + length / 2,
        length / 2 - body.vertices[5, 0],
    )

    def end(z: float, facing: int) -> float:
        lean = (z - body_z0) / (belt - body_z0)
        return length / 2 - taper_front * lean if facing > 0 else -length / 2 + taper_rear * lean

    z_plate, z_lamps = body_z0 + 0.12, belt - 0.1
    patches = []
    for facing in (1, -1):
        patches += _plate_and_lamps(end(z_plate, facing), w, z_plate, z_lamps, facing)
        patches[-2:] = [
            p._replace(vertices=p.vertices + [end(z_lamps, facing) - end(z_plate, facing), 0, 0]) for p in patches[-2:]
        ]
    return merge([body, cabin, *_wheels((-axle, axle), w / 2 - 0.12, r, 0.11, zb + r), *patches])


def truck(w, length, h, rng, attribute=None) -> Mesh:
    r = 0.48
    zb = -h / 2
    cab_length = rng.uniform(0.17, 0.28) * length
    cab_height = rng.uniform(0.7, 1.0) * h
    split = length / 2 - cab_length
    cab = block(
        (split, length / 2), (-w / 2 + 0.05, w / 2 - 0.05), (zb + 0.4, zb + cab_height), taper_x=(0, 0.2), taper_y=0.1
    )
    if rng.random() < 0.3:  # a pickup-like or flatbed truck: low cargo walls
        cargo = block((-length / 2, split - 0.1), (-w / 2, w / 2), (zb + 0.5, zb + rng.uniform(0.45, 0.6) * h))
    else:
        cargo = block((-length / 2, split - 0.1), (-w / 2, w / 2), (zb + 0.55, h / 2))
    axles = [length / 2 - cab_length / 2, -length / 2 + 0.2 * length] + (
        [-length / 2 + 0.2 * length + 2 * r + 0.1] if length > 7 else []
    )
    cab = cab.with_material(GLASS, HEXA_FRONT)
    rear = _plate_and_lamps(-length / 2, w, zb + 0.75, zb + 0.95, -1)
    return merge([cab, cargo, *_wheels(axles, w / 2 - 0.15, r, 0.15, zb + r), *rear])


def bus(w, length, h, rng, attribute=None) -> Mesh:
    r = 0.5
    zb = -h / 2
    body = block((-length / 2, length / 2), (-w / 2, w / 2), (zb + 0.35, h / 2), taper_x=(0.1, 0.2), taper_y=0.12)
    body = body.with_material(GLASS, HEXA_FRONT)  # the windscreen
    rear = _plate_and_lamps(-length / 2, w, zb + 0.7, zb + 1.0, -1)
    front = _plate_and_lamps(length / 2, w, zb + 0.55, zb + 0.75, 1)
    wheels = _wheels((-length / 2 + 0.25 * length, length / 2 - 0.2 * length), w / 2 - 0.15, r, 0.15, zb + r)
    return merge([body, *wheels, *rear, *front])


def trailer(w, length, h, rng, attribute=None) -> Mesh:
    r = 0.48
    zb = -h / 2
    base = rng.uniform(0.9, 1.3)
    if rng.random() < 0.25:  # a flatbed with a low load
        box = block(
            (-length / 2, length / 2 - 0.8),
            (-w / 2, w / 2),
            (zb + base, zb + base + rng.uniform(0.3, 0.5) * (h - base)),
        )
    else:
        box = block((-length / 2, length / 2 - 0.8), (-w / 2, w / 2), (zb + base, h / 2))
    hitch = tube((length / 2 - 0.8, 0, zb + base), (length / 2, 0, zb + base - 0.2), 0.15)
    axles = [-length / 2 + 0.15 * length, -length / 2 + 0.15 * length + 2 * r + 0.1]
    rear = _plate_and_lamps(-length / 2, w, zb + base - 0.1, zb + base - 0.1, -1)
    strip = _patch(
        -length / 2, (-w / 2 + 0.05, w / 2 - 0.05), (zb + base + 0.05, zb + base + 0.1), -1
    )  # reflective tape
    return merge([box, hitch, *_wheels(axles, w / 2 - 0.15, r, 0.15, zb + r), *rear, strip])


def construction_vehicle(w, length, h, rng, attribute=None) -> Mesh:
    zb = -h / 2
    r = float(np.clip(0.18 * h, 0.4, 0.7))
    deck = zb + 2 * r * 0.8
    body = block((-length / 2, length / 2 * 0.3), (-w / 2, w / 2), (zb + 0.3, deck + 0.5))
    cab_x = rng.uniform(-0.35, 0.0) * length
    cab = block(
        (cab_x, cab_x + 0.3 * length), (-w / 2 + 0.1, w / 2 * 0.3), (deck + 0.5, zb + rng.uniform(0.75, 1.0) * h)
    ).with_material(GLASS, HEXA_SIDES)
    # An arm (excavator, crane or loader) from the deck forward and up or down
    tip_z = zb + rng.uniform(0.2, 1.0) * h
    arm = tube((cab_x + 0.2 * length, w / 4, deck + 0.6), (length / 2 - 0.3, w / 4, tip_z), rng.uniform(0.25, 0.45))
    bucket = block(
        (length / 2 - 0.6, length / 2), (-w / 2 + 0.1, w / 2 - 0.1), (max(zb, tip_z - 0.8), max(zb, tip_z - 0.8) + 0.7)
    )
    return merge(
        [body, cab, arm, bucket, *_wheels((-length / 2 + 0.2 * length, 0.1 * length), w / 2 - 0.25, r, 0.25, zb + r)]
    )


def _rider(x_seat: float, z_seat: float, x_bar: float, z_bar: float, z_top: float, pedal_z: float, rng) -> list[Mesh]:
    """A seated rider: torso from the seat to the shoulders, head, arms to the bar, legs to the pedals."""
    lean = rng.uniform(0.1, 0.35)
    shoulder_z = z_top - 0.28
    shoulder = (x_seat + lean * (shoulder_z - z_seat) * 0.6, 0.0, shoulder_z)
    head = sphere((shoulder[0] + 0.05, 0, z_top - 0.12), (0.11, 0.09, 0.12))
    torso = tube((x_seat, 0, z_seat), shoulder, 0.3)
    parts = [torso, head]
    for side in (-1, 1):
        parts.append(tube((shoulder[0], side * 0.18, shoulder_z - 0.05), (x_bar, side * 0.25, z_bar), 0.08))
        knee = (x_seat + 0.3, side * 0.14, z_seat + 0.05)
        parts.append(tube((x_seat, side * 0.12, z_seat), knee, 0.13))
        parts.append(tube(knee, (x_seat + 0.25, side * 0.14, pedal_z), 0.1))
    return parts


def bicycle(w, length, h, rng, attribute=None) -> Mesh:
    zb = -h / 2
    r = float(np.clip(0.2 * length, 0.28, 0.36))
    x_rear, x_front = -length / 2 + r, length / 2 - r
    wheels = [cylinder((x, 0, zb + r), r, 0.02).with_material(DARK) for x in (x_rear, x_front)]
    seat = (x_rear + 0.35 * (x_front - x_rear), 0.0, zb + 2 * r + 0.25)
    bar = (x_front - 0.08, 0.0, zb + 2 * r + 0.35)
    crank = (seat[0] + 0.05, 0.0, zb + r)
    frame = [
        tube((x_rear, 0, zb + r), crank, 0.04), tube(crank, seat, 0.04), tube(seat, bar, 0.04),
        tube(crank, bar, 0.045), tube((x_front, 0, zb + r), bar, 0.04), tube((x_rear, 0, zb + r), seat, 0.03),
        tube((bar[0], -0.28, bar[2]), (bar[0], 0.28, bar[2]), 0.04), block((seat[0] - 0.12, seat[0] + 0.1), (-0.08, 0.08), (seat[2], seat[2] + 0.05)),
    ]  # fmt: skip
    reflector = _patch(x_rear - 0.05, (-0.04, 0.04), (zb + 2 * r + 0.1, zb + 2 * r + 0.16), -1, depth=0.02)
    parts = wheels + frame + [reflector]
    if attribute == "with_rider":
        parts += _rider(seat[0], seat[2] + 0.05, bar[0], bar[2], h / 2, zb + r - 0.1, rng)
    return merge(parts)


def motorcycle(w, length, h, rng, attribute=None) -> Mesh:
    zb = -h / 2
    r = 0.3
    x_rear, x_front = -length / 2 + r, length / 2 - r
    wheels = [cylinder((x, 0, zb + r), r, 0.07).with_material(DARK) for x in (x_rear, x_front)]
    body = block(
        (x_rear + 0.1, x_front - 0.15), (-0.2, 0.2), (zb + r, zb + 2 * r + 0.2), taper_x=(0.1, 0.25), taper_y=0.05
    )
    seat_z = zb + 2 * r + 0.25
    seat = block((x_rear, x_rear + 0.6), (-0.15, 0.15), (zb + 2 * r + 0.1, seat_z))
    bar = (x_front - 0.15, 0.0, zb + 2 * r + 0.45)
    fork = tube((x_front, 0, zb + r), bar, 0.07)
    handle = tube((bar[0], -0.35, bar[2]), (bar[0], 0.35, bar[2]), 0.04)
    lamps = [
        _patch(x_rear, (-0.1, 0.1), (zb + 2 * r + 0.0, zb + 2 * r + 0.08), -1),  # tail lamp and plate
        _patch(x_front - 0.05, (-0.08, 0.08), (bar[2] - 0.2, bar[2] - 0.08), 1),  # headlamp
    ]
    parts = wheels + [body, seat, fork, handle, *lamps]
    if attribute == "with_rider":
        parts += _rider(x_rear + 0.3, seat_z, bar[0], bar[2], h / 2, zb + r, rng)
    return merge(parts)


def pedestrian(w, length, h, rng, attribute=None) -> Mesh:
    zb = -h / 2
    hip = zb + 0.52 * h
    shoulder = zb + 0.81 * h
    if attribute == "sitting_lying_down":
        hip = zb + 0.3 * h
        shoulder = zb + 0.75 * h
    stride = rng.uniform(0.1, 0.4) * length if attribute == "moving" else rng.uniform(0.0, 0.1) * length
    parts = [
        block((-0.11, 0.11), (-0.17, 0.17), (hip, shoulder), taper_y=0.02),
        sphere((0.02, 0, shoulder + 0.13), (0.1, 0.085, 0.12)),
        tube((0, 0, shoulder), (0.02, 0, shoulder + 0.05), 0.1),
    ]
    for side, phase in ((-1, 1), (1, -1)):
        foot_x = phase * stride / 2
        parts.append(tube((0, side * 0.09, hip), (foot_x, side * 0.1, zb + 0.08), 0.13))
        parts.append(block((foot_x - 0.06, foot_x + 0.2), (side * 0.1 - 0.05, side * 0.1 + 0.05), (zb, zb + 0.08)))
        hand_x = -phase * stride / 3
        parts.append(tube((0, side * 0.2, shoulder - 0.03), (hand_x, side * 0.24, hip - 0.05), 0.08))
    return merge(parts)


def traffic_cone(w, length, h, rng, attribute=None) -> Mesh:
    zb = -h / 2
    base = block((-length / 2, length / 2), (-w / 2, w / 2), (zb, zb + 0.04))
    radius = 0.35 * min(w, length)
    z0, z1 = zb + 0.04, h / 2
    cone = cylinder((0, 0, (z0 + z1) / 2), radius, (z1 - z0) / 2, axis=2, radius_top=0.025, n=10)

    def radius_at(z: float) -> float:
        return radius + (0.025 - radius) * (z - z0) / (z1 - z0) + 0.005

    # The retroreflective collar
    lo, hi = z0 + 0.5 * (z1 - z0), z0 + 0.7 * (z1 - z0)
    collar = cylinder((0, 0, (lo + hi) / 2), radius_at(lo), (hi - lo) / 2, axis=2, radius_top=radius_at(hi), n=10)
    return merge([base, cone, collar.with_material(RETRO)])


def barrier(w, length, h, rng, attribute=None) -> Mesh:
    """A jersey barrier: a tapered profile across its length; nuScenes barriers are long along their y axis."""
    zb = -h / 2
    if rng.random() < 0.5:
        return block((-length / 2, length / 2), (-w / 2, w / 2), (zb, h / 2), taper_x=(0.3 * length, 0.3 * length))
    # A fence-like barrier: a board on two feet
    board = block((-0.03, 0.03), (-w / 2, w / 2), (zb + 0.3 * h, h / 2))
    feet = [block((-length / 2, length / 2), (y - 0.1, y + 0.1), (zb, zb + 0.08)) for y in (-w / 2 + 0.1, w / 2 - 0.1)]
    legs = [tube((0, y, zb + 0.08), (0, y, zb + 0.3 * h), 0.05) for y in (-w / 2 + 0.1, w / 2 - 0.1)]
    return merge([board, *feet, *legs])


BUILDERS: dict[str, Callable] = {
    "car": car,
    "truck": truck,
    "bus": bus,
    "trailer": trailer,
    "construction_vehicle": construction_vehicle,
    "bicycle": bicycle,
    "motorcycle": motorcycle,
    "pedestrian": pedestrian,
    "traffic_cone": traffic_cone,
    "barrier": barrier,
}


def build(cls: str, wlh, rng: np.random.Generator, attribute: str | None = None) -> tuple[Mesh, np.ndarray]:
    """
    The model of a class for a target size, and the size (w, length, h) of its tight box. The mesh is centred in its box.
    :param cls: The class name (a key of BUILDERS)
    :param wlh: The requested size: width (y), length (x), height (z)
    :param rng:
    :param attribute: The attribute name (with_rider, moving, sitting_lying_down, ...) where it changes the shape
    :return: (mesh in the box frame, wlh of the box)
    """
    w, length, h = (float(x) for x in wlh)
    mesh = BUILDERS[cls](w, length, h, rng, attribute)
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    size = hi - lo
    target = np.array([length, w, h])
    scale = np.clip(target / np.maximum(size, 1e-6), 0.8, 1.25)
    vertices = (mesh.vertices - (lo + hi) / 2) * scale
    size = size * scale
    box = np.maximum(size, target)
    vertices[:, 2] += (size[2] - box[2]) / 2  # on the floor of the box
    return mesh._replace(vertices=vertices), np.array([box[1], box[0], box[2]])
