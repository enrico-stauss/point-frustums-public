"""
Visit every page of a running expmgr instance on a phone and a desktop viewport, save screenshots and fail on
JavaScript errors (uses browser.py, i.e. headless Chrome).

    python tools/expmgr/dev/ui_check.py http://127.0.0.1:8770 CLI_KEY OUTDIR [EXPERIMENT_WITH_POINTCLOUDS]

CLI_KEY: the content of training_logs/expmgr/cli-key. The browser is paired per viewport (sessions labelled
"ui_check", revoked at the end).
"""

import json
import os
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request


# Fills the add-host dialog with endless hours without a poll (JSON would make them null), then with Slots "abc", and
# submits; throws unless the dialog shows each field's error
BAD_SLOTS = """(async () => {
  const d = document.querySelector('dialog[open]');
  d.querySelector('#hf-alias').value = 'ui-check-host';
  d.querySelector('#hf-workdir').value = '/nonexistent';
  d.querySelector('#hf-more').open = true;
  d.querySelector('#hf-poll-hours').value = '1e999';
  d.querySelector('#hf').requestSubmit();
  await new Promise((r) => setTimeout(r, 300));
  const hours = d.querySelector('#hf-msg').innerText;
  if (!hours.includes('hours without a poll')) throw new Error('no dialog error for 1e999 hours: ' + hours);
  d.querySelector('#hf-poll-hours').value = '';
  d.querySelector('#hf-slots').value = 'abc';
  d.querySelector('#hf').requestSubmit();
  await new Promise((r) => setTimeout(r, 300));
  const msg = d.querySelector('#hf-msg').innerText;
  if (!msg.includes('Slots must be a whole number')) throw new Error('no dialog error for Slots abc: ' + msg);
  return msg;
})()"""

# Switches the add-host dialog to the kind colab; throws unless its session field shows and the idle text is colab's
COLAB_KIND = """(() => {
  const d = document.querySelector('dialog[open]');
  const kind = d.querySelector('#hf-kind');
  d.querySelector('#hf-msg').innerHTML = '';
  d.querySelector('#hf-more').open = false;
  d.querySelector('#hf-workdir').value = '';
  kind.value = 'colab';
  kind.dispatchEvent(new Event('change', { bubbles: true }));
  const help = d.querySelector('#hf-idle-help').innerText;
  if (d.querySelector('#hf-colab').hidden || !help.includes('colab stop')) throw new Error('no colab fields: ' + help);
  const cache = d.querySelector('#hf-cache').placeholder;
  if (cache !== '/content/expmgr/cache') throw new Error('the default stream cache is not shown: ' + cache);
  if (!d.querySelector('#hf-ssh-entry [data-copy]')) throw new Error('no copy button at the ssh entry');
  // Enter in a field clicks the form's first submit button
  const enter = [...d.querySelector('#hf').elements].find((e) => e.type === 'submit');
  if (enter.innerText !== 'Add') throw new Error('Enter presses ' + enter.innerText);
  const entry = () => d.querySelector('#hf-ssh-entry pre').textContent;
  if (!entry().includes('IdentityFile <SSH_KEY_FILE>')) throw new Error('no placeholder for the key: ' + entry());
  const key = d.querySelector('[data-key]');
  if (key) {
    key.click();
    if (!entry().includes('IdentityFile ' + key.dataset.key)) throw new Error('the key was not put in: ' + entry());
    if (d.querySelector('#hf-fill').innerText) throw new Error('something to fill in though the key is chosen');
    key.click();
  }
  return 'colab kind: ' + help;
})()"""

# Switches the add-host dialog to the first plugin that can be used; throws unless its fields show, required as the plugin
# says, the default stream cache is the server's for its disk, one that cannot be read is no choice, and the fields are gone
# with the kind ssh. And a Colab host that starts or stops is shown so, though the Colab CLI still says what was before
PLUGIN_KIND = """(async () => {
  const { machineBadge } = await import('/js/hostmachine.js');
  for (const [state, session_running] of [['starting', false], ['stopping', true]]) {
    const shown = machineBadge({ colab: { session_running }, machine: { state } });
    if (!shown.includes(state)) throw new Error(`a colab host that is ${state} has the badge "${shown}"`);
  }
  const d = document.querySelector('dialog[open]'), kind = d.querySelector('#hf-kind');
  const plugins = [...kind.options].filter((o) => o.value.startsWith('plugin:'));
  const usable = plugins.find((o) => !o.disabled);
  if (!usable) return 'plugin kind: none installed';
  const choose = (value) => { kind.value = value; kind.dispatchEvent(new Event('change', { bubbles: true })); };
  choose('ssh');
  if (d.querySelector('[data-field]') || d.querySelector('#hf-poll').hidden) throw new Error('the kind ssh has the wrong fields');
  const toFill = () => d.querySelector('#hf-fill').textContent;
  if (!toFill().includes('<ADDRESS>') || !toFill().includes('<USERNAME_ON_THE_HOST>')) throw new Error('not said what to fill in: ' + toFill());
  choose(usable.value);
  if (toFill().includes('<ADDRESS>') || !toFill().includes('<USERNAME_ON_THE_VM>')) throw new Error('not said what to fill in for a plugin: ' + toFill());
  const fields = [...d.querySelectorAll('[data-field]')];
  for (const f of fields) if (!f.closest('label').nextElementSibling?.innerText) throw new Error('no help at the field ' + f.dataset.field);
  if (!fields.some((f) => f.required)) throw new Error('no required field of the plugin');
  if (!d.querySelector('#hf-colab').hidden) throw new Error('colab fields at a plugin');
  if (d.querySelector('#hf-idle').value !== '20') throw new Error('a billed machine without an idle stop');
  if (!d.querySelector('#hf-idle-help').innerText.includes('this server stops the machine')) throw new Error('the idle text is for another kind');
  const about = (await (await fetch('/api/plugins')).json()).find((p) => 'plugin:' + p.name === usable.value);
  const cache = d.querySelector('#hf-cache').placeholder;
  if (cache.endsWith('/cache') !== (about.machine.disk === 'ephemeral')) throw new Error(`a disk that is ${about.machine.disk} with the default cache ${cache}`);
  return 'plugin kind: ok, ' + fields.map((f) => f.dataset.field) + ', not usable: ' + plugins.filter((o) => o.disabled).length;
})()"""

# Opens the edit dialog of the first host of a plugin; throws unless its card and its fields show the machine's values
EDIT_PLUGIN = """(async () => {
  const hosts = await (await fetch('/api/hosts')).json();
  const h = hosts.find((x) => x.kind === 'plugin');
  if (!h) return 'plugin edit: no such host';
  const card = [...document.querySelectorAll('.host-card')].find((c) => c.dataset.name === h.alias);
  for (const value of Object.values(h.provider_fields)) if (!card.innerText.includes(value)) throw new Error('not on the card: ' + value);
  if (h.machine.state === 'stopped' && !card.querySelector('[data-host-act=start]')) throw new Error('a machine that is off without Start');
  card.querySelector('[data-host-act=edit]').click();
  await new Promise((r) => setTimeout(r, 500));
  const d = document.querySelector('dialog[open]');
  for (const [name, value] of Object.entries(h.provider_fields)) {
    const shown = d.querySelector(`[data-field="${name}"]`)?.value;
    if (shown !== value) throw new Error(`${name} is ${shown}, not ${value}`);
  }
  return 'plugin edit: ok';
})()"""

# Opens the edit dialog of the first colab host (the one with its Colab lines)
EDIT_COLAB = """(() => {
  const card = [...document.querySelectorAll('.host-actions')].find((c) => c.innerText.includes(' runtime'));
  if (!card) return 'no colab host';
  card.querySelector('[data-host-act=edit]').click();
  const d = document.querySelector('dialog[open]');
  if (d.querySelector('#hf-colab').hidden || !d.querySelector('#hf-session').value) throw new Error('edit dialog without the session');
  return 'colab edit: ' + d.querySelector('#hf-session').value;
})()"""

# Cut off content: the page is wider than the screen, or a visible card or table reaches over its edge or got almost no
# width. The last does not widen the page: a table with its own horizontal scroll fits into a column of a few pixels.
# Not found: a table without .table-wrap, and a card that ends on the screen while its parent scrolls or cuts it off
LAYOUT = """(() => {
  const page = document.documentElement.scrollWidth;
  if (page > innerWidth + 1) return 'layout: horizontal overflow: ' + page;
  for (const el of document.querySelectorAll('main .card, main .table-wrap')) {
    if (!el.checkVisibility()) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 120 || r.right > innerWidth + 1)
      return `layout: cut off: ${el.id || el.className}, ${Math.round(r.width)} px wide, ends at ${Math.round(r.right)} of ${innerWidth}`;
  }
  return true;
})()"""

# Touches the first chart: a scroll that starts on it must not open the tooltip, a held or sideways finger opens it, and
# pointercancel alone closes it (iOS may send no pointerleave after it). A new touch closes what a touch without an end
# left open, and only two taps reset the zoom, not flicks, sideways moves or a pinch; throws otherwise
CHART_TOUCH = """(async () => {
  const el = [...document.querySelectorAll('.chart')].find((c) => c.clientWidth && c.querySelector('.tooltip'));
  if (!el) return 'chart touch: no chart';
  const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
  const send = (type, dx, dy, id = 77) => el.dispatchEvent(new PointerEvent(type, {
    pointerType: 'touch', pointerId: id, isPrimary: id === 77, bubbles: true, clientX: x + dx, clientY: y + dy }));
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const expect = (open, what) => {
    if (el.querySelector('.tooltip').hidden === open) throw new Error('chart tooltip ' + (open ? 'closed' : 'open') + ' ' + what);
  };
  send('pointerdown', 0, 0); expect(false, 'as a finger lands');
  send('pointermove', 2, 20); expect(false, 'on a vertical move');
  await wait(300); expect(false, 'later in a vertical move');
  send('pointercancel', 2, 20);
  await wait(300);
  send('pointerdown', 0, 0); await wait(300); expect(true, 'under a held finger');
  send('pointercancel', 0, 0); expect(false, 'after a held finger scrolled');
  await wait(300);
  send('pointerdown', 0, 0); send('pointermove', 20, 2); expect(true, 'on a sideways move');
  send('pointerup', 20, 2); expect(false, 'after the finger lifted');
  await wait(300);
  send('pointerdown', 0, 0); await wait(300); expect(true, 'under a finger whose end gets lost');
  send('pointerdown', 0, 0); expect(false, 'as the next finger lands');
  send('pointerup', 0, 0);
  const chart = el.closest('.chart-card')._chart;
  // A held finger would select the text around the chart
  if (matchMedia('(pointer: coarse)').matches && getComputedStyle(el.closest('.chart-card')).userSelect !== 'none')
    throw new Error('the text around a chart can be selected on a touch screen');
  const swipe = (dx, dy) => { send('pointerdown', 0, 0); send('pointermove', dx, dy); send('pointerup', dx, dy); };
  const pinch = () => { send('pointerdown', 0, 0); send('pointerdown', 40, 0, 78); send('pointerup', 40, 0, 78); send('pointerup', 0, 0); };
  const tap = () => swipe(0, 0);
  for (const [what, first, resets] of [['flick', () => swipe(0, 20), false], ['sideways move', () => swipe(20, 0), false],
                                       ['pinch', pinch, false], ['tap', tap, true]]) {
    await wait(350);
    chart.setView([0, 1]);
    first(); tap();
    if (!chart.state.view !== resets) throw new Error('a ' + what + ' and a tap: zoom reset is ' + !chart.state.view);
  }
  return 'chart touch: ok';
})()"""

# Clicks legend entries of the first chart with several curves: the others fade for 5 s in all charts that have the entry, a second click switches and starts
# the time again, neither a refresh nor a zoom ends or freezes it, and a chart that is gone has no timer; throws otherwise
LEGEND_FADE = """(async () => {
  const card = [...document.querySelectorAll('.chart-card')].find((c) => c.clientWidth && c.querySelectorAll('.legend .entry').length > 1);
  if (!card) throw new Error('no chart with a legend of several curves');
  const chart = card._chart, picture = () => card.querySelector('canvas').toDataURL();
  const entry = (i) => card.querySelectorAll('.legend .entry')[i];
  const until = (t) => new Promise((done) => setTimeout(done, t - performance.now()));
  const expect = (label, what) => {
    const pressed = [...card.querySelectorAll('.legend [aria-pressed=true]')].map((b) => b.dataset.label).join();
    const clear = [...new Set(chart.opts.series.filter((s) => !chart.faded(s)).map((s) => s.label))];
    if (pressed !== (label || '') || (label ? clear.join() !== label : clear.length < 2))
      throw new Error('legend ' + what + ': pressed ' + pressed + ', not faded ' + clear);
  };
  card.scrollIntoView({ block: 'center' });
  if (matchMedia('(pointer: coarse)').matches && entry(0).offsetHeight < 28) throw new Error('legend entry too small to touch: ' + entry(0).offsetHeight);
  const first = entry(0).dataset.label, second = entry(1).dataset.label, plain = picture();
  const start = performance.now();
  entry(0).focus(); entry(0).click(); expect(first, 'after a click');
  const faded = picture();
  if (faded === plain) throw new Error('the other curves are not faded');
  await until(start + 4500);
  const switched = performance.now();
  entry(1).click(); expect(second, 'after a click on another entry');
  if ([plain, faded].includes(picture())) throw new Error('the second entry does not take over');
  chart.set(chart.opts); expect(second, 'after a refresh');
  const [x0, x1] = chart.fullX;
  chart.setView([x0, (x0 + x1) / 2]); expect(second, 'after a zoom');
  chart.reset();
  await until(start + 5300); expect(second, '5 s after the first click');
  await until(switched + 5300); expect(null, '5 s after the last click');
  if (picture() !== plain) throw new Error('the chart does not look as before the click');
  if (document.activeElement !== entry(0)) throw new Error('a refresh took the focus from the legend entry');
  document.activeElement.blur();
  const box = document.body.appendChild(document.createElement('div')).appendChild(document.createElement('div'));
  const gone = new Charts.LineChart(box, { ...chart.opts, highlight: new Charts.Highlight() });
  let drawn = 0;
  gone.highlight.on(first); gone.destroy(); box.parentElement.remove();
  gone.draw = () => { drawn += 1; };
  await until(performance.now() + 5300);
  if (drawn) throw new Error('a destroyed chart still draws');
  return 'legend fade: ok';
})()"""

# Switches the charts to the time a run has trained: x is the server's elapsed time, the tooltip says it with the epoch or
# step, the ticks are readable times and a zoom works; throws otherwise. Returns the note under the switch
TIME_VIEW = """(async () => {
  const { elapsedText, elapsedTicks } = await import('/js/xaxis.js');
  for (const [s, text] of [[0, '0'], [44.6, '45 s'], [750, '12 min 30 s'], [3599.7, '1 h'], [12000, '3 h 20 min'], [191400, '2 d 5 h 10 min']])
    if (elapsedText(s) !== text) throw new Error(s + ' s reads ' + elapsedText(s));
  for (const [lo, hi, labels] of [[0, 200, '0,1 min,2 min,3 min'], [0, 6000, '0,30 min,1 h,1 h 30 min'], [0, 8e5, '0,2 d,4 d,6 d,8 d'], [-60, 140, '0,1 min,2 min'], [90000, 90004, '1 d 1 h,1 d 1 h 1 s,1 d 1 h 2 s,1 d 1 h 3 s,1 d 1 h 4 s']])
    if (elapsedTicks(lo, hi, 4).map((t) => t.label).join() !== labels) throw new Error('ticks ' + elapsedTicks(lo, hi, 4).map((t) => t.label));
  const on = () => document.querySelector('#xaxis .on').dataset.x;
  if (on() !== 'epoch') throw new Error('the x axis starts with ' + on());
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  document.querySelector('#xaxis [data-x=time]').click();
  const card = [...document.querySelectorAll('.chart-card')].find((c) => c.clientWidth && c.querySelectorAll('.legend .entry').length > 1);
  const chart = card._chart;
  for (let i = 0; i < 50 && chart.opts.xLabel !== 'time'; i++) await wait(100);
  const points = chart.opts.series[0].points;
  if (on() !== 'time' || chart.opts.xLabel !== 'time' || !points.length) throw new Error('no charts over time');
  // Of a toy run: some seconds, counted from its launch and rising, whatever the day
  if (points.some(([x], i) => !(x >= 0 && x < 3600) || (i && x < points[i - 1][0]))) throw new Error('elapsed: ' + points.map((p) => p[0]));
  card.scrollIntoView({ block: 'center' });
  const r = chart.canvas.getBoundingClientRect();
  chart.hover(r.left + r.width / 2);
  const tip = card.querySelector('.tooltip').innerText;
  if (!/^time .*(s|min|0)\\b/.test(tip) || !/(epoch|step) \\d/.test(tip)) throw new Error('tooltip: ' + tip);
  chart.hover(null);
  const [x0, x1] = chart.fullX;
  chart.setView([x0, (x0 + x1) / 2]);
  if (chart.plot.dom.x1 !== (x0 + x1) / 2) throw new Error('no zoom over time');
  chart.reset();
  return 'time view: ok, note: ' + document.querySelector('#xaxis-note').innerText;
})()"""

# On the Metrics tab opened again: the axis is still time; then back to the default, for the next device
TIME_KEPT = """(async () => {
  if (document.querySelector('#xaxis .on').dataset.x !== 'time') throw new Error('the x axis is not kept');
  document.querySelector('#xaxis [data-x=epoch]').click();
  return 'time view: kept';
})()"""

# The duel's predictions by level: what the cells of the grids say, then a click on a cell: the numbers it shows, the
# filter of the page and the battle map cells it marks; a second click clears it (none if neither ledger has levels)
DUEL_LEVELS = """(() => {
  const cell = () => document.querySelector('#d-levels .lvl-cell:not(.none)');
  if (!cell()) return 'duel levels: none';
  const el = document.querySelector('#d-levels');
  const cells = [...el.querySelectorAll('.lvl-cell:not(.none)')].map((b) => b.title).join(' | ');
  const top = el.getBoundingClientRect().top;
  cell().click();
  const moved = Math.abs(el.getBoundingClientRect().top - top) > 1 ? 'moved' : 'in place';
  const filter = document.querySelector('#d-filter').innerText;
  const marked = document.querySelectorAll('svg.battle .cell.sel').length;
  const numbers = el.innerText.replace(/\\s+/g, ' ');
  cell().click();
  return ['duel levels: ' + cells, numbers, filter, 'marked ' + marked, moved, 'then ' + document.querySelector('#d-filter').innerText].join(' | ');
})()"""

# What the Log tab shows: the log's name in the switch (none without the switch), the note and the text
LOG_TAB = """(() => {
  const files = document.querySelector('#log-file');
  const shown = files.hidden ? 'no switch' : files.querySelector('.on').innerText;
  return '%s: ' + [shown, document.querySelector('#log-note').innerText, document.querySelector('#log').innerText.slice(-200)].join(' | ');
})()"""


# The code choice of the render card (prefix r) and of the Duel's build form (prefix b): what is missing, whether the
# button waits for a choice, and that a choice enables it
CODE_CHOICE = """((prefix) => {
  const choice = document.querySelector('#' + prefix + '-code'), go = document.querySelector('#' + prefix + '-go');
  if (!choice) return 'code choice: none';
  const why = document.querySelector('#' + prefix + '-why')?.innerText || '', asked = go.disabled;
  if (choice.options.length > 1) { choice.value = choice.options[1].value; choice.onchange?.(); }
  return 'code choice: ' + JSON.stringify({ prefix, why, asked, first: choice.options[0].text, next: choice.options[1]?.text, ready: !go.disabled });
})"""


# The running experiments in the header (names: theirs): one link that names each once for a screen reader, in a pane
# that ends on the screen. Names wider than the pane move, and a refresh of the header does not start them over. With
# reduced motion (set on Windows servers) they rest and the pane scrolls
TICKER = """(async (names) => {
  const links = document.querySelectorAll('#sched a'), pane = links[0];
  if (links.length !== 1 || pane.getAttribute('href') !== '#/compare?running') throw new Error('not one link to the running view');
  const [read, copy] = pane.querySelectorAll('.ticker-track > span');
  if (read?.textContent !== names.join(' · ') || !copy?.ariaHidden) throw new Error('names: ' + read?.textContent);
  const r = pane.getBoundingClientRect();
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (r.left < 0 || r.right > innerWidth || getComputedStyle(pane).overflowX !== (still ? 'auto' : 'hidden')) throw new Error('the pane is not bounded');
  const wide = read.offsetWidth > pane.clientWidth, [loop] = pane.getAnimations({ subtree: true });
  if ((wide && !still) !== !!loop) throw new Error(loop ? 'names that fit, or with reduced motion, move' : 'cut off names rest');
  if (loop) {
    const speed = (read.offsetWidth + 40) / loop.effect.getComputedTiming().duration * 1000;
    if (Math.abs(speed - 45) > 1) throw new Error('the names move at ' + speed + ' px/s');
    const before = loop.currentTime;
    await (await import('/js/main.js')).refreshSched();
    const [after] = pane.getAnimations({ subtree: true });
    if (!pane.isConnected || after !== loop || !(after.currentTime >= before)) throw new Error('a refresh starts the names over');
  }
  return 'ticker: ' + (loop ? 'moves' : wide ? 'scrolls' : 'rests');
})(%s)"""

# The view of the running experiments (names: theirs): a card for each; another run is added to them, the selection
# goes into the address and stays over a refresh (every 5 s)
RUNNING_VIEW = """(async (names) => {
  const cards = () => [...document.querySelectorAll('#c-side .exp-card')].map((c) => c.dataset.name);
  const same = (a, b) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());
  if (!same(cards(), names)) throw new Error('cards: ' + cards());
  const other = document.querySelector('#c-list input:not(:checked)');
  if (!other) throw new Error('no experiment left to select');
  other.click();
  await new Promise((done) => setTimeout(done, 5500));
  const all = [...names, other.value];
  if (!same(cards(), all) || !other.checked) throw new Error('cards with ' + other.value + ': ' + cards());
  if (!same((new URLSearchParams(location.hash.split('?')[1]).get('names') || '').split(','), all)) throw new Error('address: ' + location.hash);
  return 'running view: ' + document.querySelector('#c-tabs .active').innerText + ', ' + names.length + ' running';
})(%s)"""


def main() -> int:
    base, token, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)

    def call(path, method="GET", body=None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        return json.load(
            urllib.request.urlopen(urllib.request.Request(f"{base}/api{path}", data, headers, method=method))
        )

    experiments = call("/experiments")
    kinds = call("/job-kinds")
    datasets = [d["id"] for d in call("/datasets") if d.get("locations") is not None]
    names = [e["name"] for e in experiments]
    active = call("/system")["active"]
    # Runs with a value of any key metric of the project
    with_metrics = [e["name"] for e in experiments if e.get("summary")]
    pc = sys.argv[4] if len(sys.argv) > 4 else (names[0] if names else None)
    pages = [
        ("list", "#/"),
        ("hosts", "#/hosts"),
        ("system", "#/system"),
        ("compare", "#/compare?names=" + ",".join(with_metrics[:3])),
        ("compare-overview", "#/compare?names=" + ",".join(with_metrics[:3]) + "&tab=overview"),
        ("compare-config", "#/compare?names=" + ",".join(with_metrics[:3]) + "&tab=config"),
        ("running", "#/compare?running"),
    ]
    pages += [("data", "#/data")] + [(f"data-{i}", f"#/data/{d}") for i, d in enumerate(datasets)]
    if names:
        e = with_metrics[0] if with_metrics else names[0]
        pages += [(f"{tab}", f"#/exp/{e}/{tab}") for tab in ("overview", "config", "metrics", "log", "images")]
    if pc:
        pages += [
            ("pointclouds", f"#/exp/{pc}/pointclouds"),
            ("code", f"#/exp/{pc}/code"),
            ("views", f"#/exp/{pc}/views"),
        ]
    # A run that trains without epochs next to one with them
    by_steps = [e["name"] for e in experiments if e.get("summary") and e["progress"]["epoch"] is None][:1]
    if by_steps:
        pages += [("no-epochs", "#/compare?names=" + ",".join(with_metrics[:1] + by_steps))]
    # The Log tab of a preparation that goes on and of one that failed
    for status in ("preparing", "failed"):
        pages += [(f"log-{status}", f"#/exp/{e['name']}/log") for e in experiments if e["status"] == status][:1]
    ledgers = call("/ledgers")
    if len(ledgers) >= 2:
        a, b = (urllib.parse.quote(f"{led['experiment']}|{led['file']}", safe="") for led in ledgers[:2])
        pages += [("duel", f"#/duel?a={a}&b={b}"), ("duel-same", f"#/duel?a={b}&b={b}")]
    steps = []
    for device in ("phone", "desktop"):
        steps.append({"device": device})
        code = call("/pair", "POST", {"label": "ui_check"})["code"]
        steps.append({"goto": f"{base}/login?code={code}&next=" + urllib.parse.quote("/#/", safe=""), "settle": 2.5})
        for label, route in pages:
            steps.append({"eval": f"location.hash = {json.dumps(route)}; 1", "settle": 3})
            steps.append({"eval": LAYOUT})
            steps.append({"shot": os.path.join(out, f"{device}-{label}.png")})
            if label == "list":
                # The history's differences to the baseline, for the caller to check
                steps.append(
                    {
                        "eval": "'differences: ' + [...document.querySelectorAll('.delta')].map((d) => d.innerText + ' ' + d.classList[1]).join('; ')"
                    }
                )
            if label == "list" and active:
                steps.append({"eval": TICKER % json.dumps(active)})
            if label == "running":
                steps.append({"eval": RUNNING_VIEW % json.dumps(active)})
                steps.append({"shot": os.path.join(out, f"{device}-running-added.png")})
            if label == "no-epochs":
                # What the charts are drawn over and how far the runs are, for the caller to check
                steps.append(
                    {
                        "eval": "'without epochs: ' + [...document.querySelectorAll('#xaxis-note, .table-wrap td:nth-child(3)')].map((x) => x.innerText).join(' | ')"
                    }
                )
            if label == "compare-config":
                # The keys that differ, for the caller to check
                steps.append({"eval": "'config table: ' + document.querySelector('#c-side').innerText"})
            if label in ("compare", "overview"):
                # What the page says about the environments the runs trained in, for the caller to check
                box = "#c-env" if label == "compare" else "#environment"
                steps.append({"eval": f"'environment on {label}: ' + document.querySelector('{box}')?.innerText"})
            if label == "duel":
                steps.append({"eval": "document.querySelector('.duel-build').open = true; 1", "settle": 0.5})
                steps.append({"eval": CODE_CHOICE + "('b')", "settle": 0.3})
                # The duel's warnings (two ledgers that differ in data, rule or classes), for the caller to check
                steps.append(
                    {"eval": "'duel warnings: ' + (document.querySelector('#duel-body .msg.err')?.innerText || 'none')"}
                )
            if label.startswith("duel"):
                # The predictions by level, for the caller to check
                steps.append({"eval": DUEL_LEVELS})
            if label.startswith("log"):
                steps.append({"eval": LOG_TAB % label})
            if label == "log-preparing":
                # The other log, chosen by hand, stays over a refresh (every 4 s)
                steps.append({"eval": "document.querySelector('#log-file [data-f=run]').click(); 1", "settle": 5})
                steps.append({"eval": LOG_TAB % "log-chosen"})
                steps.append({"shot": os.path.join(out, f"{device}-log-chosen.png")})
            if label.startswith("data-"):
                # The groups of the catalog: per group the parts it covers and per copy what it holds
                steps.append(
                    {
                        "eval": "'groups: ' + (document.querySelector('.ck-card .grps')?.closest('.card').innerText.replace(/\\s+/g, ' ') || 'none')"
                    }
                )
                # One split of a group: a click on its head selects its chunks, a second group's adds to them
                steps.append(
                    {
                        "eval": "(() => { const v = [...document.querySelectorAll('.ck-card .grp-seg.ul')].filter((b) => b.dataset.s === 'val'); if (!v.length) return 'no split heads'; v[0].click(); const one = document.querySelector('.ck-sheet')?.innerText.split('\\n')[0]; if (v[1]) v[1].click(); const r = 'split selected: ' + one + ' then ' + (document.querySelector('.ck-sheet')?.innerText || 'no pane').toLowerCase().replace(/\\s+/g, ' ') + ' | marked ' + document.querySelectorAll('.grp-leg.on').length; document.querySelector('[data-clear]')?.click(); return r; })()",
                        "settle": 0.5,
                    }
                )
                # The chunk view (if the dataset has one): open the first group over the page, with the time it took
                steps.append(
                    {
                        "eval": "(() => { const g = document.querySelector('.ck-card [data-gopen]'); if (!g) return 'no chunk view'; const t = performance.now(); g.click(); return 'group open: ' + document.querySelectorAll('.ck-ov [data-c]').length + ' chunk boxes in ' + Math.round(performance.now() - t) + ' ms'; })()",
                        "settle": 0.5,
                    }
                )
                steps.append({"shot": os.path.join(out, f"{device}-{label}-group.png")})
                # The open group's legend: val selects only this group's val chunks
                steps.append(
                    {
                        "eval": "(() => { const b = document.querySelector('.ck-ov-legend [data-s=\\'val\\']'); if (!b) return 'overlay legend: none'; b.click(); const r = 'overlay legend: ' + (document.querySelector('.ck-sheet')?.innerText.split('\\n')[0] || 'no pane'); b.click(); return r; })()",
                        "settle": 0.3,
                    }
                )
                # Select the open group: the pane opens over it with its objects per class and actions
                steps.append(
                    {
                        "eval": "(() => { const b = document.querySelector('.ck-ov-head [data-gsel]'); if (!b) return 'no group open'; b.click(); return 'group selected: ' + (document.querySelector('.ck-sheet')?.innerText || 'no pane').toLowerCase(); })()",
                        "settle": 0.5,
                    }
                )
                steps.append({"shot": os.path.join(out, f"{device}-{label}-selected.png")})
            if label == "metrics":
                steps.append({"eval": CHART_TOUCH, "settle": 0.3})
            if label in ("metrics", "compare"):
                steps.append({"eval": LEGEND_FADE, "settle": 0.3})
                steps.append({"eval": TIME_VIEW, "settle": 1})
                steps.append({"shot": os.path.join(out, f"{device}-{label}-time.png")})
            if label == "metrics":
                steps.append({"eval": "location.hash = '#/hosts'; 1", "settle": 2})
                steps.append({"eval": f"location.hash = {json.dumps(route)}; 1", "settle": 3})
                steps.append({"eval": TIME_KEPT, "settle": 1})
            if label == "hosts":
                # The dialog that adds a host: open, shoot, close
                steps.append({"eval": "document.querySelector('#add-host').click(); 1", "settle": 1.5})
                steps.append({"shot": os.path.join(out, f"{device}-hosts-add.png")})
                # A count that is no whole number is refused in the dialog, not sent (as null)
                steps.append({"eval": BAD_SLOTS, "settle": 0.5})
                steps.append({"shot": os.path.join(out, f"{device}-hosts-add-error.png")})
                # The kind colab: its session and GPU fields and the idle text of a runtime stopped from here
                steps.append({"eval": COLAB_KIND, "settle": 0.3})
                steps.append({"shot": os.path.join(out, f"{device}-hosts-add-colab.png")})
                # The kind of a plugin, if one is installed: its fields
                steps.append({"eval": PLUGIN_KIND, "settle": 0.3})
                steps.append({"shot": os.path.join(out, f"{device}-hosts-add-plugin.png")})
                steps.append({"eval": "document.querySelector('#hf-close').click(); 1", "settle": 0.3})
                steps.append({"eval": EDIT_PLUGIN, "settle": 0.5})
                steps.append({"shot": os.path.join(out, f"{device}-hosts-edit-plugin.png")})
                steps.append({"eval": "document.querySelector('#hf-close')?.click(); 1", "settle": 0.3})
                # The edit dialog of a colab host, if there is one
                steps.append({"eval": EDIT_COLAB, "settle": 0.5})
                steps.append({"shot": os.path.join(out, f"{device}-hosts-edit-colab.png")})
                steps.append({"eval": "document.querySelector('#hf-close')?.click(); 1", "settle": 0.3})
            if label == "pointclouds":
                # The frame's dataset and annotated region, for the caller to check
                steps.append({"eval": "'pc info: ' + (document.querySelector('#pc-info')?.innerText || 'none')"})
                steps.append({"eval": CODE_CHOICE + "('r')", "settle": 0.3})
            if label == "system" and any(k["scope"] == "global" for k in kinds):
                # The form of the first job of the project: open, check, close
                steps.append({"eval": "document.querySelector('#sys [data-kind]').click(); 1", "settle": 1.5})
                steps.append({"eval": "document.querySelector('#jf-check').click(); 1", "settle": 2.5})
                steps.append({"shot": os.path.join(out, f"{device}-jobform.png")})
                steps.append({"eval": "document.querySelector('#jf-close').click(); 1", "settle": 0.5})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
        json.dump(steps, fp)
    here = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run([sys.executable, os.path.join(here, "browser.py"), fp.name], capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode:
        print(proc.stderr, file=sys.stderr)  # browser.py's own failure (Chrome missing, no DevTools connection)
    for session in call("/sessions")["sessions"]:
        if session["label"] == "ui_check":
            call(f"/sessions/{session['id']}", "DELETE")
    cut_off = [line for line in proc.stdout.splitlines() if '"layout: ' in line]
    for line in cut_off:
        print("LAYOUT", line)
    return 1 if proc.returncode or cut_off else 0


if __name__ == "__main__":
    sys.exit(main())
