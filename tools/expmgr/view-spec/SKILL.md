---
name: expmgr-view
description: Log data of any kind from a training or a job with expmgr and show it in its web UI with a custom view. Use it when asked to log X and show it as Y in expmgr (an overlay, a heatmap, a spectrogram, a table, any plot but a scalar's curve) and to change or repair a view in .expmgr/views.
---
# Show any data of a run in expmgr

A **producer** logs data as artifacts, and a **view**, a manifest and one HTML file, draws them. Neither needs a build
or a restart of the server. A scalar needs no view: `run.log({"name": value}, step)` gives it a chart.

## Log it

In `with expmgr.run(total_steps=n) as run:` call `run.log_artifact(media_type, step, key, meta=None, data=b"")`. In
Lightning call `add_artifact`, with the same arguments, of the store (None outside expmgr and on ranks above 0):
`store = next((l.experiment for l in trainer.loggers if type(l).__name__ == "ExpmgrLogger"), None)`.
- `media_type`: `<project>/<name>@v<version>` in lower case, the form of `meta` and `data`. Raise the version if the
  view would misread the new or the old data; a manifest can list both.
- `step`: an integer; a resume drops the later ones. `key`: what is shown, e.g. `val/clip-7` (up to 200 characters), the
  same at other steps and in other runs: no step, run or time in it. Logged twice, both stay, the newer first.
- `meta`: a JSON object, up to 4096 bytes, that comes with the list: shape, unit, caption. `data`: bytes, a string
  (UTF-8), or a value stored as JSON (NaN and infinities become null).
- **Limits**: 4 MB per artifact, 64 MB per run. More is left out without an error, as the training's log and the Views
  tab say. Multiply bytes, keys and steps first; downsample, store `uint8` or a PNG instead of JSON, log fewer steps.
  The options `EXPMGR_ARTIFACT_MB` and `EXPMGR_ARTIFACTS_MB` of an experiment raise them. Wrong arguments raise.

For data made after the training, add a job to the main checkout's `expmgr.toml`, then `expmgr reload`:
```toml
[[jobs]]
kind = "heatmap.make"
scope = "experiment"                 # or "checkpoint", which has {ckpt} too
produces = "my-project/heatmap@v1"   # puts a button for the job on the Views tab
argv = ["{python}", "make_heatmaps.py", "{metrics_db}"]   # no shell; runs in the experiment's worktree
```
Its script calls `add_artifact` of `store = expmgr.store.MetricsStore(sys.argv[1])`, then `store.close()`. Start it with
the button or `expmgr job-run heatmap.make --experiment GROUP/NAME --wait`; for a run on a host only after its training.
Before a second time, `expmgr artifacts-delete GROUP/NAME --media-type TYPE`, or all is there twice.

## Show it

The view is the directory `.expmgr/views/<id>/` of the server's **main checkout** (the first of `git worktree list`),
not of an experiment's worktree. Its `manifest.json` has only these keys: `id` (the directory's name, of `a-z 0-9 - _`),
`title`, `media_types` (exact, with the version), `supports_compare` (default false), `entry` (default `index.html`, up
to 5 MB; a `.js` file runs as a classic script in an empty page). Its code has `window.expmgr` (version 1):

| Call | Result |
|---|---|
| `context()` | `{experiments, media_types, theme: "light" \| "dark", width, height}`; the first experiment is the page's |
| `listArtifacts({experiment?, media_type?})` | `[{experiment, id, media_type, key, step, wall_time, meta, bytes}]`, the newest steps first, at most 2000; without arguments the page's experiment and all declared types |
| `fetchArtifact(artifact)` | the `ArrayBuffer` of an entry of that list |
| `ready()` | (no promise) says that the view is drawn. One that never does is ended after 20 s without a request |

- **Inline everything**: blocked are the network (a CDN, `fetch`, even of `blob:`), other files, workers, `eval`,
  WebAssembly, storage, dialogs, downloads, navigation. A PNG: `img.src = URL.createObjectURL(new Blob([buffer]))`.
- **Runs**: with `supports_compare`, `experiments` (as `GROUP/NAME`) has up to 7 more, chosen on the tab. List each: one
  may have other steps or nothing. Draw all with one scale. If there is nothing, say so, and call `ready()` as well.
- **Look**: text and background follow the theme; for other colours use `light-dark(#06c, #8cf)` in CSS and `theme` on a
  canvas. The frame scrolls, and is about 360 px wide on a phone: let things wrap and shrink.
- **Text** goes in by `textContent`, never `innerHTML`. A failed call rejects: leave it uncaught, the tab shows errors.

## Example: `log_heatmap(run.log_artifact, step, "val/clip-7", attention, "head 0")`

`heatmap.py` in the code that trains:
```python
import numpy as np


def log_heatmap(log, step: int, key: str, array, caption: str = "") -> None:
    """A 2D array of values from 0 to 1 for the view heatmap. `log`: `run.log_artifact` or a store's `add_artifact`"""
    array = np.asarray(array)
    every = max(1, -(-max(array.shape) // 256))  # at most 256 x 256 bytes: a run has 64 MB for all keys and steps
    pixels = (255 * np.clip(np.nan_to_num(array[::every, ::every]), 0, 1)).astype("uint8")
    log("my-project/heatmap@v1", step, key, {"shape": pixels.shape, "caption": caption}, pixels.tobytes())
```
`.expmgr/views/heatmap/manifest.json` and `index.html`:
```json
{"id": "heatmap", "title": "Heatmaps", "media_types": ["my-project/heatmap@v1"], "supports_compare": true, "entry": "index.html"}
```
```html
<!doctype html>
<style>
  body { margin: 12px; font: 14px system-ui; } select { max-width: 100%; }
  #runs { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 260px), 1fr)); gap: 16px; margin-top: 12px; }
  figure { margin: 0; overflow-wrap: anywhere; } canvas { width: 100%; image-rendering: pixelated; }
</style>
<label>Key <select id="key"></select></label> <label>Step <input id="step" type="range" min="0"></label>
<div id="runs">No heatmap was logged.</div>
<script type="module">
const [key, step, runs] = ["key", "step", "runs"].map((id) => document.getElementById(id));
const { experiments } = await expmgr.context();
const lists = await Promise.all(experiments.map((experiment) => expmgr.listArtifacts({ experiment }))); // one per run
const all = lists.flat(), steps = [...new Set(all.map((a) => a.step))].sort((a, b) => a - b);
key.append(...[...new Set(all.map((a) => a.key))].sort().map((k) => new Option(k)));
step.value = step.max = steps.length - 1; // the newest
async function figure(list, i) {
  const at = steps[step.value], a = list.find((a) => a.key === key.value && a.step <= at); // the newest up to this step
  const [figure, canvas, text] = ["figure", "canvas", "figcaption"].map((tag) => document.createElement(tag));
  text.textContent = `${experiments[i]}: ${a ? `step ${a.step}, ${a.meta.caption}` : `none up to step ${at}`}`;
  figure.append(text);
  if (!a) return figure;
  const [height, width] = a.meta.shape, image = new ImageData(width, height);
  new Uint8Array(await expmgr.fetchArtifact(a)).forEach((v, k) => image.data.set([v, v, v, 255], 4 * k));
  Object.assign(figure.insertBefore(canvas, text), { width, height }).getContext("2d").putImageData(image, 0, 0);
  return figure;
}
let last = 0;
key.onchange = step.oninput = async () => {
  const mine = ++last, figures = await Promise.all(lists.map(figure));
  if (mine === last) runs.replaceChildren(...figures); // else another step was chosen meanwhile
};
if (all.length) await key.onchange();
expmgr.ready();
</script>
```

## Check it

Log with a short run, open `<server>/#/exp/GROUP/NAME/views` (`expmgr open` logs in this machine's browser, `expmgr
pair` prints a login link), and reload the page after an edit of the view or for newer steps. The usual mistakes:
- The tab does not offer the view: it is not in the main checkout, or its `media_types` are not the logged ones.
- "did not become ready": `ready()` was not reached. Artifacts are missing: the tab says what was left out for its size.
- It was looked at with one key, step or run ("Compare with"), in one theme, or not at a phone's width.
