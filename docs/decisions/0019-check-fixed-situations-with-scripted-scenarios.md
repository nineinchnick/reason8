# 0019. Check fixed situations with scripted scenarios

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

A change to the bot is judged by 20 games of 20.5 minutes against stock BARb
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)). What matters for
the bot's army (a raid on its extractors, a push on its front, its commander
in danger) happens in those games a few times each, at moments and places of
their own, so whether the bot still defends shows only in the whole run, an
hour of nine engines, and is mixed there with everything else the games did.

The game can start from a fixed situation with what it ships: its "Scenario
Loadout" gadget places the units a start script lists, as for the game's own
single-player scenarios. Started that way, a game is the same until the bot
acts (a raid that set out at once showed on the bot's radar at 15.4 to 15.6 s
in 40 games), and a game of 4 or 5 minutes takes 44 s and 5.4 GB
([`evaluation.md`](../reference/evaluation.md#scripted-scenarios)). What the
bot then does differs from game to game whatever the seed, as in the 20 games.

A scripted scenario is one team against one. The army general knows only the
places of 8v8 games, so it cannot play one
([`evaluation.md`](../reference/evaluation.md#scripted-scenarios)). A
**mid-game branch** keeps the 8v8 game around a situation: it is a real 8v8
game between AIs, continued from a chosen moment.

## Decision

Fixed situations are checked with scripted scenarios, short games that are run
locally next to the 20-game comparison. Checks that need an 8v8 game use
mid-game branches, among them those of combat trades and extractor defense in
the [Phase 3 exit gate](../../README.md#roadmap). The comparison still decides
whether a change goes in.

Scripted scenarios are for evaluation only and are **never training data**.
Mid-game branches are permitted both for 8v8 evaluation checks and for
training the army general's push plan. A branch uses no cheats, no god mode
and no scripted setup, and starts from a game between AIs, never from a
player's.

For scripted scenarios:

- **A scenario is a file**: the map, the game time, the bot's units and the
  enemy's with their places, and the enemy's orders
  (`reason8/evaluation/scenarios/`). A base of the middle of a game is taken
  from a game the bot played against an AI
  (`reason8 eval scenario-from-state`) and may be edited by hand. Nothing in a
  scenario comes from players' games.
- **The situation is set up with the game's own loadout gadget**, and the bot
  plays its team through the engine's interface for AIs as in any game: one
  team of the bot against one scripted team.
- **The enemy is scripted, not played**: no AI holds its team, and a widget of
  ours on the spectating host gives its units move and fight orders at fixed
  seconds, so that it does the same in every game. A spectator may give orders
  only in the engine's god mode, so every scenario game runs with cheats and
  god mode on. Only the host uses them, only for those orders, and each game's
  result records that it ran that way.
- **The bot plays with the options of the 20-game comparison**: one order a
  decision and the limits off, today.
- **Two builds are compared like two runs** (`reason8 eval scenario-compare`):
  10 games a build of each scenario, every measure's difference with a 95%
  interval. Seeds are no pairs.
- **Scenarios do not run in CI**: they need the engine, the game and a built
  bot, and their numbers are compared between builds, not against a threshold.

## Consequences

- An army change can be looked at in a quarter of an hour per build before the
  20 games are played, and a change that is not about the army can be checked
  for what it broke there.
- A scenario or a branch says what the bot does in one situation, not how well
  it plays. A bot can do better in every check and worse in the games: what it
  gives up elsewhere to defend does not show in a few minutes.
- What 10 games a build find is in
  [`evaluation.md`](../reference/evaluation.md#scripted-scenarios): about 0.8
  of the 4 extractors of the raid.
- A game with cheats on is not a game a player could have, so the scripted
  scenario games are never mixed with the evaluation games either.
- A scenario is tied to the map and to the unit types of the game version it
  names; a balance patch that renames a unit stops the command, and one that
  changes units changes the numbers, so the build compared with is played
  again after it.
- One team against one leaves out the allies, whose army the army model is
  shown. Where that matters, a mid-game branch is the check.
- What the general learns from branches comes from situations that AIs' games
  reach, not from those of players' games
  ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
