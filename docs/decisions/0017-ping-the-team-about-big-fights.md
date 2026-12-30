# 0017. Ping the team about tactical situations on the map

- **Status:** Accepted
- **Date:** 2026-12-30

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

The unified player action loop
([ADR 0006](0006-one-network-decides-building-and-the-army.md)) emits team map
pings directly as a native player action (unless the AI option `team_pings` is
off) and receives teammates' map pings as explicit inputs alongside standard
game alerts (enemy spotted, T3 spotted, under attack, nuke warning):

- **Map pings, not chat:** A marker points at a map location using BAR's
  native map-point channel so human teammates and bots receive it alike.
  Direct plan sharing between bots stays off by default.
- **"Bot:" prefix when hosted by a player:** The engine shows an AI's marker
  under its host's name, so markers carry a `"Bot:"` label when appropriate to
  distinguish them from a human host's own markers.
- **Never visible to the enemy:** A bot pings only when its host plays on its
  ally team or spectates, as the start script says.
- **Anti-spam rate limiting:** Keep per-bot and per-ally-team burst and
  20-minute caps (at most 12 pings per bot in any rolling 20 minutes, burst 3
  refilling 1 per 100 s; shared ally-team burst 6 refilling 1 per 15 s) and
  suppress duplicate markers at the same map cell within 60 s so bots do not
  echo one another's pings.

## Consequences

- Every emitted or held-back ping is logged to the event file
  ([`event-file.md`](../reference/event-file.md)).
- Pings are not actions of the command budget
  ([ADR 0004](0004-play-under-human-like-limits.md)).
- Team pings are learned directly from players' map markers inside the same
  network that plays the game, rather than maintained as separate auxiliary
  heads.
