"""
Camera views of a sample for the web viewer: per camera the image file (relative to the nuScenes data root) and the
projection from the point cloud's coordinate system (EGO, or the lidar sensor, at the lidar timestamp) to the image
pixels. The browser loads the images from the server (/api/camera-file) and draws boxes and points itself; nothing is
copied.

The lookup needs the nuScenes metadata. Loading the trainval tables takes ~30 s and several GB, so by default only the
small v1.0-mini tables are used (EXPMGR_CAMERA_VERSIONS=v1.0-mini,v1.0-trainval to add others): samples of other scenes
get no views. Images that are not on disk are skipped (e.g. the trainval camera files without their download).
"""

import os
from functools import lru_cache

import numpy as np
import yaml

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")


def data_roots(repo: str) -> dict[str, str]:
    """{version: data root} from the repository's .data-root.yaml (without prompting, unlike data_root_getter)"""
    path = os.path.join(repo, ".data-root.yaml")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fp:
        return (yaml.safe_load(fp) or {}).get("NuScenes", {}) or {}


@lru_cache(maxsize=4)
def database(version: str, root: str):
    from nuscenes import NuScenes  # pylint: disable=import-outside-toplevel

    return NuScenes(version=version, dataroot=root, verbose=False)


def _matrix(translation, rotation, inverse: bool = False) -> np.ndarray:
    from nuscenes.utils.geometry_utils import transform_matrix  # pylint: disable=import-outside-toplevel
    from pyquaternion import Quaternion  # pylint: disable=import-outside-toplevel

    return transform_matrix(translation, Quaternion(rotation), inverse=inverse)


def views_from_db(db, sample_token: str, coos: str = "EGO") -> list[dict]:
    """The camera views of a sample (see module docstring); [] if the sample is unknown"""
    try:
        sample = db.get("sample", sample_token)
    except KeyError:
        return []
    reference = db.get("sample_data", sample["data"]["LIDAR_TOP"])
    pose = db.get("ego_pose", reference["ego_pose_token"])
    coos_to_global = _matrix(pose["translation"], pose["rotation"])
    if coos != "EGO":
        sensor = db.get("calibrated_sensor", reference["calibrated_sensor_token"])
        coos_to_global = coos_to_global @ _matrix(sensor["translation"], sensor["rotation"])
    views = []
    for camera in CAMERAS:
        if camera not in sample["data"]:
            continue
        record = db.get("sample_data", sample["data"][camera])
        if not os.path.exists(os.path.join(db.dataroot, record["filename"])):
            continue
        calibration = db.get("calibrated_sensor", record["calibrated_sensor_token"])
        camera_pose = db.get("ego_pose", record["ego_pose_token"])
        global_to_camera = _matrix(calibration["translation"], calibration["rotation"], inverse=True) @ _matrix(
            camera_pose["translation"], camera_pose["rotation"], inverse=True
        )
        projection = np.asarray(calibration["camera_intrinsic"]) @ (global_to_camera @ coos_to_global)[:3, :]
        views.append({
            "sensor": camera,
            "file": record["filename"],
            "width": int(record.get("width") or 1600),
            "height": int(record.get("height") or 900),
            "projection": [round(float(x), 6) for x in projection.reshape(-1)],
        })  # fmt: skip
    return views


def coos_of(datamodule) -> str:
    """The coordinate system of the point clouds and annotations (EGO unless configured otherwise)"""
    try:
        return datamodule.dataset.annotations.coos
    except AttributeError:
        return "EGO"


def camera_views(sample_token: str | None, repo: str, coos: str = "EGO") -> list[dict]:
    """The camera views of a sample from the first configured version that knows it; [] if none does"""
    if not sample_token:
        return []
    roots = data_roots(repo)
    versions = os.environ.get("EXPMGR_CAMERA_VERSIONS", "v1.0-mini").split(",")
    for version in versions:
        root = roots.get(version)
        if not root or not os.path.isdir(os.path.join(root, version)):
            continue
        try:
            views = views_from_db(database(version, root), sample_token, coos)
        except Exception:  # pylint: disable=broad-except
            continue
        if views:
            return views
    return []
