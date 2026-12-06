"""
Rasters of the nuScenes map expansion for placing synthetic objects: per location, at 0.5 m per pixel,
    layers:  uint8 bit mask (DRIVABLE, LANE, CROSSING, WALKWAY, CARPARK)
    heading: uint8, the driving direction of the nearest lane pixel (256 steps per turn); in a car park its orientation
    edge:    uint8, in lane pixels the distance to the nearest pixel outside all lanes (0.1 m steps, capped at 25.5 m)
    centre:  uint8, in lane pixels the distance to the centreline of the pixel's lane (0.1 m steps, capped at 25.5 m)
Row r, column c is the pixel with its lower left corner at global (x, y) = (c, r) * resolution. The files are memory
mapped so the data workers share them.

The map JSON is read directly (the devkit's map API needs an old matplotlib style); lane centrelines come from the
devkit's arcline path utilities.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

DRIVABLE, LANE, CROSSING, WALKWAY, CARPARK = 1, 2, 4, 8, 16
LOCATIONS = ("boston-seaport", "singapore-hollandvillage", "singapore-onenorth", "singapore-queenstown")
LEFT_HAND_TRAFFIC = {"boston-seaport": False}  # Singapore drives on the left
RASTERS = ("layers", "heading", "edge", "centre")


def heading_to_uint8(yaw):
    return np.round(np.mod(yaw, 2 * np.pi) / (2 * np.pi) * 256).astype(np.int64) % 256


def uint8_to_heading(code):
    return np.asarray(code, np.float64) * (2 * np.pi / 256)


class _Polygons:
    def __init__(self, data: dict):
        self.nodes = {n["token"]: (n["x"], n["y"]) for n in data["node"]}
        self.polygons = {p["token"]: p for p in data["polygon"]}

    def rings(self, token: str) -> tuple[np.ndarray, list[np.ndarray]]:
        p = self.polygons[token]
        exterior = np.array([self.nodes[t] for t in p["exterior_node_tokens"]])
        holes = [np.array([self.nodes[t] for t in h["node_tokens"]]) for h in p["holes"]]
        return exterior, holes


def _draw(image: Image.Image, rings: tuple[np.ndarray, list[np.ndarray]], resolution: float, value: int, offset=(0, 0)):
    """Fill the exterior with value and the holes with 0 (PIL also fills the pixels on the lower boundary: the masks
    are up to half a pixel too large there)."""
    draw = ImageDraw.Draw(image)
    exterior, holes = rings
    for ring, fill in [(exterior, value)] + [(h, 0) for h in holes]:
        if len(ring) >= 3:
            xy = (ring / resolution - 0.5 - np.asarray(offset)).ravel().tolist()
            draw.polygon(xy, fill=fill)


def build_location(map_json: Path, out_dir: Path, resolution: float = 0.5) -> dict:
    from nuscenes.map_expansion.arcline_path_utils import discretize_lane  # pylint: disable=import-outside-toplevel

    data = json.loads(Path(map_json).read_text())
    polygons = _Polygons(data)
    width_m, height_m = data["canvas_edge"]
    shape = (int(np.ceil(height_m / resolution)), int(np.ceil(width_m / resolution)))

    def mask_of(tokens) -> np.ndarray:
        # Drawn at twice the resolution, a pixel is inside if most of its 4 sub-pixels are (PIL fills the boundary
        #   pixels, at full resolution the masks would grow by up to a pixel)
        image = Image.new("L", (2 * shape[1], 2 * shape[0]), 0)
        for token in tokens:
            _draw(image, polygons.rings(token), resolution / 2, 1)
        fine = np.asarray(image, dtype=np.uint8)
        return fine.reshape(shape[0], 2, shape[1], 2).sum((1, 3)) >= 3

    lanes = data["lane"] + data["lane_connector"]
    layers = np.zeros(shape, np.uint8)
    layers |= mask_of([t for r in data["drivable_area"] for t in r["polygon_tokens"]]) * np.uint8(DRIVABLE)
    lane_mask = mask_of([r["polygon_token"] for r in lanes])
    layers |= lane_mask * np.uint8(LANE)
    layers |= mask_of([r["polygon_token"] for r in data["ped_crossing"]]) * np.uint8(CROSSING)
    layers |= mask_of([r["polygon_token"] for r in data["walkway"]]) * np.uint8(WALKWAY)
    carpark = mask_of([r["polygon_token"] for r in data["carpark_area"]])
    layers |= carpark * np.uint8(CARPARK)

    # The heading of each lane pixel from its own lane's centreline (lane connectors overlap at junctions: the one
    #   drawn last wins), then every other pixel takes the heading of its nearest lane pixel
    heading = np.zeros(shape, np.uint8)
    centre = np.full(shape, 255, np.uint8)
    for record in lanes:
        paths = data["arcline_path_3"].get(record["token"])
        if not paths:
            continue
        poses = np.array(discretize_lane(paths, resolution / 2))
        exterior, holes = polygons.rings(record["polygon_token"])
        lo = np.floor(exterior.min(0) / resolution).astype(int) - 1
        hi = np.ceil(exterior.max(0) / resolution).astype(int) + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, (shape[1], shape[0]))
        if (hi <= lo).any():
            continue
        image = Image.new("L", tuple((hi - lo).tolist()), 0)
        _draw(image, (exterior, holes), resolution, 1, offset=lo)
        rows, cols = np.nonzero(np.asarray(image, dtype=bool))
        if len(rows) == 0:
            continue
        centres = (np.stack([cols + lo[0], rows + lo[1]], 1) + 0.5) * resolution
        distance, nearest = cKDTree(poses[:, :2]).query(centres)
        heading[rows + lo[1], cols + lo[0]] = heading_to_uint8(poses[nearest, 2])
        centre[rows + lo[1], cols + lo[0]] = np.clip(np.round(distance * 10), 0, 255).astype(np.uint8)
    _, (ri, ci) = ndimage.distance_transform_edt(~lane_mask, return_distances=True, return_indices=True)
    heading = heading[ri, ci]
    del ri, ci
    for record in data["carpark_area"]:
        if record.get("orientation") is None:
            continue
        exterior, holes = polygons.rings(record["polygon_token"])
        image = Image.new("L", (shape[1], shape[0]), 0)
        _draw(image, (exterior, holes), resolution, 1)
        heading[np.asarray(image, dtype=bool)] = heading_to_uint8(record["orientation"])

    # From the pixel centre to the border of the nearest pixel outside all lanes
    edge = (ndimage.distance_transform_edt(lane_mask) - 0.5).clip(0) * resolution
    edge = np.clip(np.round(edge * 10), 0, 255).astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, array in (("layers", layers), ("heading", heading), ("edge", edge), ("centre", centre)):
        np.save(out_dir / f"{name}.npy", array)
    meta = {"resolution": resolution, "shape": list(shape), "canvas_edge": [width_m, height_m]}
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return meta


class MapRaster:
    """The rasters of one location, memory mapped; windows around a global position."""

    def __init__(self, directory: Path, location: str):
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        self.location = location
        self.resolution = meta["resolution"]
        self.layers = np.load(directory / "layers.npy", mmap_mode="r")
        self.heading = np.load(directory / "heading.npy", mmap_mode="r")
        self.edge = np.load(directory / "edge.npy", mmap_mode="r")
        self.centre = np.load(directory / "centre.npy", mmap_mode="r")
        self.left_hand_traffic = LEFT_HAND_TRAFFIC.get(location, True)

    def window(self, x: float, y: float, radius: float) -> dict[str, np.ndarray]:
        """
        The pixels within the square of half size radius around the global position (x, y): the global coordinates of
        their centres and the raster values (outside the map: no layer).
        """
        res = self.resolution
        c0, r0 = int(np.floor((x - radius) / res)), int(np.floor((y - radius) / res))
        n = int(np.ceil(2 * radius / res)) + 1
        rows, cols = np.arange(r0, r0 + n), np.arange(c0, c0 + n)
        h, w = self.layers.shape
        rv, cv = (rows >= 0) & (rows < h), (cols >= 0) & (cols < w)
        out = {}
        for name in RASTERS:
            array = np.full((n, n), 255 if name == "centre" else 0, np.uint8)
            if rv.any() and cv.any():
                array[np.ix_(rv, cv)] = getattr(self, name)[
                    rows[rv][0] : rows[rv][-1] + 1, cols[cv][0] : cols[cv][-1] + 1
                ]
            out[name] = array
        out["x"] = np.broadcast_to((cols + 0.5) * res, (n, n))
        out["y"] = np.broadcast_to(((rows + 0.5) * res)[:, None], (n, n))
        return out

    def lookup(self, xy: np.ndarray) -> dict[str, np.ndarray]:
        """The raster values at global positions [..., 2] (outside the map: 0)."""
        res = self.resolution
        c = np.floor(xy[..., 0] / res).astype(np.int64)
        r = np.floor(xy[..., 1] / res).astype(np.int64)
        h, w = self.layers.shape
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        rc, cc = np.where(inside, r, 0), np.where(inside, c, 0)
        return {name: np.where(inside, getattr(self, name)[rc, cc], 0) for name in RASTERS}
