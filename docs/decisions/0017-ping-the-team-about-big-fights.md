# 0017. Ping the team about tactical situations on the map

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

The bot plays in teams
([ADR 0006](0006-one-network-decides-building-and-the-army.md)) and needs to
tell teammates—whether humans or bots—where fights are going badly, where an
enemy force has just been broken, or where an attack is approaching allied
economy. Players communicate these situations with short map markers rather
than chat, averaging 4.3 pings per player in the first 20 minutes with four
players in five pinging at least once
([`team-pings.md`](../research/team-pings.md)).

An earlier fixed-threshold fight rule pinged only retrospectively after losses
accumulated and did not produce calibrated predictions that could be checked
against outcomes. The engine sends an AI's map marker as the marker of the
player who hosts the AI: that player's allies see it, or only spectators when
the host spectates.

## Decision

The army general predicts three per-cell tactical pings jointly with its army
placement maps, replacing the fixed-threshold rule outright (there are no team
pings when the general does not hold the army, or when the AI option
`team_pings` is off):

- **What it predicts and says:** Evaluated at every decision moment of the
  general (every 30 s and at events) over its 12 x 12 grid of 1,024-unit cells
  and logged as events so every prediction can be scored against what
  happened:
  - `need_help` (**"Bot: Need help"**): in the next 60 s, the ally team loses
    at least 1,000 metal in this cell and its 8 neighbours and at least twice
    what the enemy loses there.
  - `enemy_weak` (**"Bot: Enemy weak here"**): the enemy lost at least 1,000
    metal of army in this cell and its 8 neighbours in the last 60 s, over the
    next 60 s its army there stays worth at most half of the allied army
    there, and it has a finished structure there to attack. An attack that
    broke on an allied base is no opening.
  - `enemy_coming` (**"Bot: Enemy coming"**): enemy army units standing in
    this cell and its 8 neighbours now (not already within 1,000 map units of
    allied economy), worth at least 1,000 metal together, come within 1,000
    map units of an allied extractor, factory, or builder in the next 60 s.
  - "Bot:" comes first because the engine shows a marker under its host's
    name, so teammates of a human host can tell the bot's markers from the
    host's own.
- **Thresholds and selection:** A kind qualifies only when its highest on-map
  cell probability reaches its manifest threshold (always at least 50%;
  calibrated defaults `0.50` for `need_help`, `0.65` for `enemy_weak`, and
  `0.90` for `enemy_coming` so frequent approach predictions do not starve
  help calls). When several kinds qualify at one moment, the one with the
  largest margin above its threshold wins.
- **Burst rate limiter and 20-minute cap:** Each bot is capped at 12 pings in
  any rolling 20-minute window (~3x players' rate), paced by an exact integer
  frame-credit burst bucket of capacity 3 refilling 1 every 100 s. Each ally
  team shares a burst bucket of capacity 6 refilling 1 every 15 s (4 per
  minute) across bots in the same process. The earlier 2:00 guard is dropped.
- **Say it once:** Bots of one ally team in the same process do not send the
  same kind of ping at the same map cell again within 60 s, the time a ping
  speaks for. A bot also sends nothing at a decision that only teammates'
  pings prompted: it has no news of its own then, and bots would answer one
  another's markers. Both hold back the marker only. The decision about the
  army stands.
- **Never visible to the enemy:** A bot pings only when its host plays on its
  ally team or spectates, as the start script says.
- **Map pings, not chat:** A marker points at the cell centre on the map,
  using BAR's native map-point channel so human teammates and bots receive it
  alike. Direct plan sharing between bots stays off by default.

## Consequences

- Each decision with a ping-enabled general writes a `general_ping_eval` event
  with all three heads' peak probabilities, canonical cells, chosen kind, and
  limiter outcome, alongside `pings_state`, `ping`, and `ping_held_back`
  ([`event-file.md`](../reference/event-file.md)).
- The thresholds, the 20-minute cap and the burst buckets live in
  `manifest.json`, allowing re-calibration without recompiling the native
  library ([`army-general-file.md`](../reference/army-general-file.md)). The
  60 s in which a team does not repeat a ping is compiled in (`SAID_FRAMES` in
  `ai/native/GeneralPings.h`).
- Pings are not actions of the command budget
  ([ADR 0004](0004-play-under-human-like-limits.md)).
- Invalid optional ping outputs at runtime disable pings with a notice without
  interrupting army placement orders.
