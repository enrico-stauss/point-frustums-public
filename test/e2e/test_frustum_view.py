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
from point_frustums.logging.frustums import MEDIA_TYPE, encode_frustums, log_frustums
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
    frustums; another target to the right (azimuth 0) with a prediction of another class only; and an unlikely prediction
    at the rear, with a cell of 5 x 4 frustums"""
    w, h = grid["splits"]
    stats, count = torch.zeros(5, h, w, dtype=torch.float16), torch.zeros(h, w, dtype=torch.long)
    stats[:, ROW, column] = torch.tensor([intensity, 5.0, 12.0, 0.5, 11.0])
    count[ROW, column] = 34
    detections = _boxes((0, 0.0, 10.0), (1, 10.0, 0.0), (0, 0.0, -10.0), score=torch.tensor([0.8, 0.4, 0.2]),
                        level=torch.tensor([1, 0, 2]))  # fmt: skip
    cells = torch.tensor([[90.0, 101.5, 14.4, 3.0], [0.0, 101.5, 7.2, 3.0], [-90.0, 101.5, 36.0, 12.0]])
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


# Zoom out as far as it goes, and say how much is drawn on the right fifth of the view
ZOOMED_OUT = """new Promise((ok) => { const view = document.querySelector('#main'), ink = document.querySelector('#ink');
  view.setPointerCapture = () => {}; // there is no such pointer
  for (const type of ['pointerdown', 'pointercancel']) view.dispatchEvent(new PointerEvent(type, { pointerId: 1, isPrimary: true }));
  view.dispatchEvent(new WheelEvent('wheel', { deltaY: 5000, cancelable: true }));
  requestAnimationFrame(() => { const w = Math.floor(ink.width / 5), data = ink.getContext('2d').getImageData(ink.width - w, 0, w, ink.height).data;
    ok(data.filter((v, i) => i % 4 === 3 && v).length / (w * ink.height)); }); })"""
# Whether something is drawn over the strip 2 % from its left and from its right end
ENDS = """new Promise((ok) => requestAnimationFrame(() => { const c = document.querySelector('#mapink'), g = c.getContext('2d');
  ok([0.02, 0.98].map((x) => g.getImageData(Math.floor(x * c.width), 0, 1, c.height).data.some((v) => v))); }))"""


# Click the middle of the view, let the mouse leave it, and read what the view says
SELECT = """new Promise((ok) => { const view = document.querySelector('#main'), r = view.getBoundingClientRect();
  view.setPointerCapture = () => {}; // there is no such pointer
  for (const type of ['pointerdown', 'pointerup', 'pointerleave'])
    view.dispatchEvent(new PointerEvent(type, { pointerId: 1, isPrimary: true, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 }));
  requestAnimationFrame(() => ok([...document.querySelectorAll('#info div')].map((d) => d.textContent))); })"""
INFO = "new Promise((ok) => requestAnimationFrame(() => ok([...document.querySelectorAll('#info div')].map((d) => d.textContent))))"


def _tick(name: str) -> dict:
    return {"frame_eval": f"document.querySelector('#{name}').click()"}


def _log(server, name: str, frames: list[tuple[int, str, Frame]]) -> None:  # noqa: F811
    """Put frames into the store of a finished run, and the view into the project"""
    shutil.copytree(VIEW, server["repo"] / ".expmgr" / "views" / "frustums", dirs_exist_ok=True)
    store = MetricsStore(_api(server, f"/experiments/g/{name}")["metrics_db"])
    for step, key, frame in frames:
        assert log_frustums(store, step, key, frame, box_groups(frame))
    store.close()


def test_the_view_draws_what_is_in_sight_and_offers_only_that(server):  # noqa: F811
    """Ensure that a cell that reaches behind the eye or over the ends of the strip is drawn as far as it is in sight, and
    that a box that is not drawn cannot be pointed at."""
    _log(server, "c", [(1, "val/0", _frame(100.0))])
    seen = _browse(server, "exp/g/c/views", [
        _in_frame("1", "document.querySelector('#at')?.textContent"), _set("score", 0.1, "input"), {"frame_eval": ENDS},
        _tick("targets"), _tick("cells"), {"frame_eval": POINT}, _tick("boxes"), {"frame_eval": POINT}, _tick("boxes"),
        # The cell at the rear (azimuth -108 to -72) from 57 to 93 degrees right of what is looked at
        _click_strip(0.5 + 105 / 360), {"frame_eval": ZOOMED_OUT}, _tick("cells"), {"frame_eval": ZOOMED_OUT},
    ])  # fmt: skip
    assert seen[2] == [True, True]
    (values,), (box, _) = seen[5][0], seen[7][0]
    assert values.startswith("intensity 100") and box.startswith("car 0.80")
    assert seen[10] == 0 and seen[12] > 0.02


def test_a_selection_is_shown_only_while_it_is_drawn(server):  # noqa: F811
    """Ensure that a box that was clicked is left out while the score or the layers hide it, and is back with them."""
    _log(server, "e", [(1, "val/0", _frame(100.0))])
    info = {"frame_eval": INFO}
    seen = _browse(server, "exp/g/e/views", [
        _in_frame("1", "document.querySelector('#at')?.textContent"), {"frame_eval": SELECT},
        _set("score", 0.9, "input"), info, _set("score", 0.3, "input"), info,
        _tick("cells"), info, _tick("boxes"), info,
        _set("score", 0.5, "input"), _click_strip(0.75), {"frame_eval": SELECT}, _tick("targets"), info,
    ])  # fmt: skip
    prediction, target, empty = "car 0.80", "target: car", "no point in this frustum"
    selected = seen[1]
    assert selected[0].startswith(prediction) and len(selected) == 2
    assert seen[3] == selected[1:] and seen[5] == selected
    assert seen[7] == selected[1:] and seen[9] == selected  # its cell or its box is enough
    assert seen[12][0].startswith(target) and seen[12][1] == empty and seen[14] == [empty]


def test_the_front_may_be_missing(server):  # noqa: F811
    """Ensure that the view names the azimuth if the meta of an artifact does not say where the front is."""
    frame = _frame(100.0)
    _log(server, "f", [])
    meta, data = encode_frustums(frame, box_groups(frame))
    del meta["front_deg"]
    store = MetricsStore(_api(server, "/experiments/g/f")["metrics_db"])
    store.add_artifact(MEDIA_TYPE, 1, "val/0", meta, data)
    store.close()
    where = "document.querySelector('#where')"
    assert _browse(server, "exp/g/f/views", [_in_frame(f"{where}.textContent", f"{where}?.textContent")]) == [
        "2 predictions · looking at azimuth 0°"
    ]


def test_the_view_shows_frustums_predictions_and_targets(server):  # noqa: F811
    """Ensure that the view shows a logged frame on the grid that the artifact names: the values of the frustum and the
    box pointed at, whether a prediction has a target and the reverse, and the step and the statistic that are chosen."""
    _log(server, "d", [(1, "val/0", _frame(0.0)), (2000, "val/0", _frame(100.0)),
                       (2000, "val/10", _frame(100.0, SECTOR, column=5))])  # fmt: skip

    at, width = "document.querySelector('#at').textContent", "document.querySelector('#map').width"
    seen = iter(_browse(server, "exp/g/d/views", [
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
