# 0019. Check fixed situations with scripted scenarios

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

A change to the bot is judged by 20 games of 20.5 minutes or 48 full games
against stock BARb
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)). What matters for
the bot's army (a raid on its extractors, a chokepoint skirmish, a coastal or
air raid, its commander in danger, a closing push) happens in those games a
few times each, at moments and places of their own, so whether the bot still
defends shows only in the whole run, an hour or more of headless engines, and
is mixed there with everything else the games did.

The game can start from a fixed situation with what it ships: its "Scenario
Loadout" gadget places the units a start script lists, as for the game's own
single-player scenarios. Started that way, a game repeats until the bot acts
(a raid that set out at once showed on the bot's radar at 15.4 to 15.6 s in 40
games). A 4-to-6-minute 8v8 scripted drill runs in about 20 to 31 s on an
unloaded host (earlier 1v1 measurements on a busy machine took 44 s and 5.4
GB, [`evaluation.md`](../reference/evaluation.md#scripted-scenarios)). What
the bot then does differs from game to game whatever the seed, as in full
games.

The army general knows only 8v8 games on the three training maps. Scripted
scenarios therefore default to an `8v8` start-script scaffold with passive
zero-unit `NullAI` on unused seats so `army_control=general` runs unmodified,
while legacy single-seat drills keep `layout = "1v1"`. A **mid-game branch**
keeps active 8v8 teammates and late-game timing around a situation: it is a
real 8v8 game between AIs, continued from a chosen moment.

## Decision

Fixed situations are checked with scripted scenarios, short games run locally
next to the paired comparisons. Both `8v8` scripted drills (with passive
`NullAI` on unused seats, so `army_control=general` runs unmodified) and
legacy `1v1` scenarios are supported alongside mid-game branches. Full paired
comparisons and benchmarks still decide whether a change goes in.

Scripted scenarios are for evaluation only and are **never training data**.
Mid-game branches are permitted both for 8v8 evaluation checks and for
training the army general's push plan. A branch uses no cheats, no god mode
and no scripted setup, and starts from a game between AIs, never from a
player's.

For scripted scenarios:

- **A scenario is a file**: the map, the game time, optional `layout` (`"8v8"`
  default or `"1v1"`), optional `[ai_options]` defaults, active bot team(s)
  (`[bot]` or multi-seat `[[bots]]`) and `[enemy]` with their units and
  places, and the enemy's orders (`reason8/evaluation/scenarios/`). A base of
  the middle of a game is taken from a game the bot played against an AI
  (`reason8 eval scenario-from-state`) and may be edited by hand. Nothing in a
  scenario comes from players' games.
- **The situation is set up with the game's own loadout gadget**, and the bot
  plays its active seat(s) through the engine's interface for AIs as in any
  game. In `8v8` scenarios, all 16 teams sit at the map's recommended 8v8
  start spots and unused seats hold passive zero-unit `NullAI`; single-seat
  `8v8` drills set `share_builders = "off"` so empty passive seats do not
  trigger tech-role handovers.
- **The enemy is scripted, not played**: `NullAI` holds its team, and a widget
  of ours on the spectating host gives its units move, fight or patrol orders
  at fixed seconds, so that it does the same in every game. A spectator may
  give orders only in the engine's god mode, so every scenario game runs with
  cheats and god mode on. Only the host uses them, only for those orders, and
  each game's result records that it ran that way.
- **The bot plays with current production limits:** Under the unified player
  loop ([ADR 0006](0006-one-network-decides-building-and-the-army.md)), drills
  run with zero waiting queue, the default difficulty constants (30-40 band),
  and viewport/fog-of-war limits on, covering individual capabilities early
  (viewport jumps to alerts, on-screen unit-kind and artillery-vs-tank
  selection, rezbot and building-type area reclaim, factory repeat,
  commander/builder/army retreats, fighter patrols, and eco-vs-army switches).
- **Two builds are compared like two runs** (`reason8 eval scenario-compare`):
  10 games a build of each scenario, every measure's difference with a 95%
  interval. Seeds are no pairs.
- **Scenarios do not run in CI**: they need the engine, the game and a built
  bot, and their numbers are compared between builds, not against a threshold.

## Consequences

- An army general, commander retreat, or C++ execution change can be screened
  in minutes across all three maps before launching 20-game or 48-game
  comparisons, and unrelated changes can be checked for regressions.
- A scenario or a branch says what the bot does in one situation, not how well
  it plays. A bot can do better in every check and worse in full games: what
  it gives up elsewhere to defend does not show in a few minutes.
- What 10 games a build find is in
  [`evaluation.md`](../reference/evaluation.md#scripted-scenarios): about 0.8
  of the 4 extractors of the legacy raid.
- A game with cheats on is not a game a player could have, so scripted
  scenario games are never mixed with evaluation games or training data.
- A scenario is tied to the map and to the unit types of the game version it
  names; a balance patch that renames a unit stops the command, and one that
  changes units changes the numbers, so the build compared with is played
  again after it.
- Passive `NullAI` seats leave out active AI teammates beyond the explicitly
  configured `[[bots]]` seats, and Scenario Loadout starts the game clock at
  frame 0. Where active 8v8 teammates or late-game builder timing matter, use
  mid-game branches or real 8v8 games.
- What the general learns from branches comes from situations that AIs' games
  reach, not from those of players' games
  ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
