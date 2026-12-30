"""
The project's view of its frustums (.expmgr/views/frustums) end to end: frames logged by point_frustums.logging, shown by
an expmgr server in headless Chrome. Skipped without the expmgr binary or Chrome.
"""

import json
import shutil
from pathlib import Path

import torch

from expmgr.store import MetricsStore
from point_frustums.logging import Frame, Frustums
from point_frustums.logging.frustums import log_frustums
from point_frustums.logging.writers import box_groups

from .test_data_page import _api
from .test_views import _browse, _in_frame, server  # noqa: F401  (a fixture)

VIEW = Path(__file__).parents[2] / ".expmgr" / "views" / "frustums"
# Not the grid of the configs: the view takes it from the artifact. The view starts at the front, 11 degrees down: in the
# frustum of row 7 and column 37
GRID = {"azimuth_deg": [-180, 180], "polar_deg": [79, 121], "splits": [50, 14]}
ROW, COLUMN = 7, 37
SECTOR = {"azimuth_deg": [40, 130], "polar_deg": [79, 121], "splits": [10, 14]}


def _boxes(*boxes: tuple, **more) -> dict[str, torch.Tensor]:
    """Boxes of 2 m as (class, x, y)"""
    n = len(boxes)
    return {
        "class": torch.tensor([b[0] for b in boxes]),
        "center": torch.tensor([[b[1], b[2], -1.9] for b in boxes]),
        "wlh": torch.full((n, 3), 2.0),
        "orientation": torch.eye(3).expand(n, 3, 3),
        **more,
    }


def _frame(intensity: float, grid: dict = GRID, column: int = COLUMN) -> Frame:
    """A frame whose only points are in one frustum. A prediction at the front, 1 m from its target, with a cell of 2 x 1
    frustums; another target to the right (azimuth 0) with a prediction of another class only"""
    w, h = grid["splits"]
    stats, count = torch.zeros(5, h, w, dtype=torch.float16), torch.zeros(h, w, dtype=torch.long)
    stats[:, ROW, column] = torch.tensor([intensity, 5.0, 12.0, 0.5, 11.0])
    count[ROW, column] = 34
    detections = _boxes((0, 0.0, 10.0), (1, 10.0, 0.0), score=torch.tensor([0.8, 0.4]), level=torch.tensor([1, 0]))
    cells = torch.tensor([[90.0, 101.5, 14.4, 3.0], [0.0, 101.5, 7.2, 3.0]])
    return Frame(points=torch.zeros(0, 4), targets=_boxes((0, 0.0, 11.0), (0, 10.0, 0.0)), detections=detections,
                 class_names=["car", "<i>bus</i>"], source="val", sample="t", scene="scene-1", front_deg=90.0,
                 frustums=Frustums(stats=stats, count=count, grid=grid, min_range=2.0, cells=cells))  # fmt: skip


# Move the mouse to the middle of the view and read what it says, and the color drawn a bit above the middle: once the
# view has drawn, in the same frame of the browser (WebGL keeps nothing longer)
POINT = """new Promise((ok) => { const view = document.querySelector('#main'), r = view.getBoundingClientRect(), image = document.querySelector('#image');
  view.dispatchEvent(new PointerEvent('pointermove', { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, pointerType: 'mouse' }));
  requestAnimationFrame(() => { const g = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height }).getContext('2d');
    g.drawImage(image, 0, 0); ok([[...document.querySelectorAll('#info div')].map((d) => d.textContent), document.querySelector('#where').textContent,
      [...g.getImageData(image.width / 2, image.height / 2, 1, 1).data].slice(0, 3)]); }); })"""
SAYS = "[document.querySelector('#at').textContent, document.querySelector('#note').textContent]"


def _set(name: str, value, event: str) -> dict:
    return {"frame_eval": f"(() => {{ const e = document.querySelector('#{name}'); e.value = {json.dumps(value)}; e.dispatchEvent(new Event('{event}')); return e.value; }})()"}  # fmt: skip


def _click_strip(x: float) -> dict:
    return {"frame_eval": f"(() => {{ const s = document.querySelector('#strip'), r = s.getBoundingClientRect(); s.dispatchEvent(new PointerEvent('pointerdown', {{ clientX: r.left + {x} * r.width, clientY: r.top + 5 }})); return 1; }})()"}  # fmt: skip


# The size of the strip's image, and [column, color] of what is not background in a row of it
STRIP = f"""(() => {{ const m = document.querySelector('#map'), row = m.getContext('2d').getImageData(0, {ROW}, m.width, 1).data;
  return [m.width, m.height, Array.from({{ length: m.width }}, (_, x) => [x, [...row.slice(4 * x, 4 * x + 3)]]).filter(([, color]) => color.join() !== '13,15,18')]; }})()"""


def test_the_view_shows_frustums_predictions_and_targets(server):  # noqa: F811
    """Ensure that the view shows a logged frame on the grid that the artifact names: the values of the frustum and the
    box pointed at, whether a prediction has a target and the reverse, and the step and the statistic that are chosen."""
    shutil.copytree(VIEW, server["repo"] / ".expmgr" / "views" / "frustums")
    store = MetricsStore(_api(server, "/experiments/g/c")["metrics_db"])
    for step, frame in ((1, _frame(0.0)), (2000, _frame(100.0))):
        assert log_frustums(store, step, "val/0", frame, box_groups(frame))
    sector = _frame(100.0, SECTOR, column=5)
    assert log_frustums(store, 2000, "val/10", sector, box_groups(sector))
    store.close()

    at, width = "document.querySelector('#at').textContent", "document.querySelector('#map').width"
    seen = iter(_browse(server, "exp/g/c/views", [
        _in_frame(SAYS, "document.querySelector('#at')?.textContent.startsWith('2,000')"), {"frame_eval": POINT}, {"frame_eval": STRIP},
        _click_strip(0.75), {"frame_eval": POINT},  # to the right
        _set("score", 0.5, "input"), {"frame_eval": POINT},
        _set("stat", "range_min", "input"), _click_strip(0.5), {"frame_eval": POINT},
        _set("stat", "intensity_mean", "input"), _set("step", 0, "input"), _in_frame(at, f"{at}.startsWith('1 ')"), {"frame_eval": STRIP},
        _set("key", "val/10", "change"), _in_frame(width, f"{width} === 10"), {"frame_eval": POINT}, {"frame_eval": STRIP},
    ]))  # fmt: skip
    background = [13, 15, 18]
    values = "intensity 100 ± 5.0, range 12 ± 0.5 m, nearest 11 m, 34 points"
    found = "car 0.80 at 10 m from level 1 (2 × 1 frustums), a target within 2 m"
    assert next(seen) == ["2,000 · scene-1", "Points nearer than 2 m are left out."]
    texts, where, color = next(seen)
    assert texts == [found, values] and where == "2 predictions · looking front" and color != background
    assert next(seen) == [50, 14, [[24, color]]]  # around the middle, where the front is; no other frustum has a color

    # Two boxes in one place: the cell of the bus is what is pointed at, until its score is too low
    next(seen)
    assert next(seen) == [
        ["<i>bus</i> 0.40 at 10 m from level 0 (1 × 1 frustums), no target within 2 m", "no point in this frustum"],
        "2 predictions · looking right", background,
    ]  # fmt: skip
    next(seen)
    missed = "target: car at 10 m, no prediction within 2 m"
    assert next(seen) == [[missed, "no point in this frustum"], "1 prediction · looking right", background]

    # Another statistic, another step (an intensity of 0 is the start of the scale), another frame: a sector of 10
    # columns, where the smallest azimuth is on the right
    next(seen), next(seen)
    texts, _, of_range = next(seen)
    assert texts == [found, values] and of_range not in (color, background)
    next(seen), next(seen)
    assert next(seen) == "1 · scene-1" and next(seen) == [50, 14, [[24, [13, 8, 135]]]]
    next(seen)
    assert next(seen) == 10
    texts, _, of_sector = next(seen)
    assert texts[-1] == values and of_sector == color and next(seen) == [10, 14, [[4, color]]]
