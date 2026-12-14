---
type: decision
status: active
date: 2026-12-14
description: agents follow expmgr through an event feed and a watcher that wakes only on significant events; expmgr starting an agent itself is anticipated, not built
related: [2026-12-13-expmgr-architecture.md, ../objects/tooling/expmgr.md, ../objects/tooling/expmgr-lifecycle.md]
superseded_by:
---

# Agents stay in the loop through expmgr's event feed

## Decision

expmgr records what happens (status changes of experiments and jobs, the queue held or released) as events in its central DB, written by SQLite triggers so that no code path can forget one. `GET /api/events` serves them with a cursor and long polling; `expmgr watch --until KINDS` blocks until the first matching event, prints it as one JSON line and exits.

An agent session follows a training by starting a watcher subagent with a short brief: it runs `expmgr watch --until ...` in the background (free while it waits), looks at the event in its small context (log tail, last metrics) and reports to the main session only when something is significant, already analysed.

Anticipated, not built (2026-12-14, the user's call): expmgr starting a headless agent itself on an event (a rule in `expmgr.toml` mapping event kinds to an agent job), so that reactions need no open session. It would run as an ordinary job in an `agent` slot, with read-only tools plus the expmgr CLI, a budget per event, a report in the run directory, and no merging, pushing or starting of trainings.

## Why

Trainings take about a day; a prompt cache lasts an hour. An agent that listens itself wakes to an uncached, long context on every event. A watcher with a short brief makes the waiting and the first look cheap, so the expensive context is woken rarely and only for what matters.

## Rejected

- The main session listening itself (Monitor on the feed): every wake re-reads the whole conversation uncached.
- Polling `expmgr ls`: misses short states, costs a request per tick, and gives no cursor to catch up after a gap.
- Emitting events from each code path: a new path that changes a status would forget its event; the triggers cannot.

## Consequences

- Event kinds are `experiment.<status>`, `job.<status>`, `queue.held`, `queue.released`; patterns `<prefix>.*` and `*.<suffix>` select them. A new kind (validation results, low disk) is added to the feed, not to a listener.
- The feed keeps the newest 20,000 events; a listener that was away passes `--after` with the last id it saw.
- The headless agent, when built, is a job kind plus an event rule: it needs no new seam.

## Reopen when

Reactions are wanted while no session is open (then build the event rule), or the feed needs kinds that a status change does not express.
