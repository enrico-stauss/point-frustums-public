import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from expmgr.cameras import CAMERAS, camera_views, data_roots, database  # noqa: E402

# The main checkout: training_logs/<worktree>/tools/expmgr/python/tests -> 6 levels up
REPO = os.environ.get("EXPMGR_REPO") or os.path.abspath(os.path.join(HERE, *[".."] * 6))
MINI = data_roots(REPO).get("v1.0-mini") if os.path.exists(os.path.join(REPO, ".data-root.yaml")) else None


@pytest.mark.skipif(
    not MINI or not os.path.isdir(os.path.join(MINI or "", "v1.0-mini")), reason="v1.0-mini not available"
)
def test_views_project_the_annotations_like_the_devkit():
    from nuscenes.utils.geometry_utils import view_points  # pylint: disable=import-outside-toplevel
    from pyquaternion import Quaternion  # pylint: disable=import-outside-toplevel

    db = database("v1.0-mini", MINI)
    sample = db.sample[5]
    views = camera_views(sample["token"], REPO)
    assert [v["sensor"] for v in views] == list(CAMERAS)
    pose = db.get("ego_pose", db.get("sample_data", sample["data"]["LIDAR_TOP"])["ego_pose_token"])
    for view in views:
        P = np.array(view["projection"]).reshape(3, 4)
        _, boxes, K = db.get_sample_data(sample["data"][view["sensor"]])
        for box in boxes:
            expected = view_points(box.center[:, None], np.array(K), normalize=True)[:2, 0]
            g = db.get_box(box.token)
            ego = Quaternion(pose["rotation"]).inverse.rotate(g.center - np.array(pose["translation"]))
            uvw = P @ np.append(ego, 1.0)
            assert np.allclose(uvw[:2] / uvw[2], expected, atol=0.05)
    assert camera_views("0" * 32, REPO) == []
