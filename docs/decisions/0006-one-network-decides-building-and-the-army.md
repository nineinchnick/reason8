# 0006. One unified player action loop for all unit types

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

A player decides what to look at, which units to select, and what to build,
repair, reclaim, produce or fight—using one stream of attention across the
whole game. Splitting that decision into separate models (a per-builder policy
for economy, a map-grid army general for combat, and separate retreat trees
and per-unit-type prototypes for rezbots or fighters) created four structural
problems:

- **Delayed, stale orders behind a waiting queue.** Separate subsystems fired
  orders independently whenever timers or idle triggers went off, overflowing
  the human action budget late in the game and parking roughly a third of
  orders in a multi-second holding queue. Removing that queue without a
  hand-written priority rule requires one player loop that chooses what to
  attend to next across both economy and army.
- **No shared unit selection.** Human players select units the same way
  regardless of unit type—selecting all units of one kind visible on screen,
  filtering artillery from tanks in a mixed selection, or recalling manual
  (`Ctrl+1..9`) and auto (`Alt+1..9`) unit groups. Separate models kept
  reinventing incompatible selection rules: one builder at a time for economy
  and map-wide multi-cell spreads for the army (which also let one army tick
  send hundreds of orders to dozens of unrelated places for one click).
- **Missing human commands across domains.** Builders lacked area orders
  (leaving rezbots spending a quarter of late-game clicks on single-target
  repairs), own-building reclaim (such as clearing wind turbines for AFUSes),
  and eco-seat commander self-destruct; fighters lacked dedicated patrol and
  interception gestures; and separate retreat trees competed with orders over
  the same click budget.
- **No unified strategic memory.** Separate stateless models could not commit
  to a game-wide strategic choice—such as pausing economy investment to push
  with the army, then switching back to economy once the threat or opportunity
  passes.

AlphaStar and AlphaStar Unplugged demonstrated that one unified gesture loop
(action, delay, queue flag, selected units, target/location) with explicit
attention over recent past steps—rather than a Long Short-Term Memory (LSTM)
recurrent network—works from human replays
([`replay-learning.md`](../research/replay-learning.md)). BAR's raw `.sdfz`
replays also record every player's camera center and zoom every 0.10 to 0.35 s
([`replay-format.md`](../reference/replay-format.md#document)), enabling real
viewport-based attention and on-screen unit-kind selection directly from our
existing re-simulated games.

Team games (8 against 8) remain the target; PvE modes and free-for-all games
are out of scope for now. The replay evidence and stand-alone design live in
[`unified-player-loop.md`](../research/unified-player-loop.md).
[Machine-learning terms](../reference/architecture.md#the-terms).

## Decision

Reason8 replaces its earlier decoupled builder, army and retreat models with
**one unified neural network** running one player action loop that commands
every unit type—constructors, rezbots and rezsubs, factories, scouts, land
army, air, navy, and commanders—through one consistent human-like interface.
Every emitted action is **one selection plus one BAR command (one player
click)**, with **zero waiting queue**
([ADR 0004](0004-play-under-human-like-limits.md)). This supersedes
[ADR 0007](0007-how-the-bot-decides-each-idle-builders-next-order.md) and
[ADR 0021](0021-share-second-tier-builders-and-pay-for-them.md).

The unified network is trained from re-simulated human games first and
improved from outcomes
([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)). Our
library evaluates it inside the game process on one CPU thread under the 50 ms
per-decision cap via ONNX Runtime
([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)). The
earlier split bot is discarded rather than maintained alongside it.

### 1. What the player sees (viewport, minimap, alerts and memory)

- **Camera viewport (center and zoom level):** The player maintains a viewport
  on the map and chooses when and where to move or zoom it, learned from
  `.sdfz` camera broadcasts. Inside the viewport, the player sees individual
  units, buildings, live wrecks and metal spots in detail (including unit
  type, health, recent damage taken, build progress and queue state).
- **Minimap and own unit groups outside the viewport:** Outside the current
  screen, the player sees a coarse minimap summary (unit presence, radar
  blips, metal spots) plus its own unit-group summaries.
- **Game alerts and team pings:** Standard BAR notifications (enemy spotted,
  T3 unit spotted, unit or commander under attack, nuke warning) and teammate
  map pings ([ADR 0017](0017-ping-the-team-about-big-fights.md)) are explicit
  inputs so the player knows where to jump the viewport even when looking
  elsewhere.
- **Strategic memory across decisions:** Alongside current game time, economy,
  and tech tier (Tier 1, Tier 2, Tier 3), the player carries explicit memory
  of recent decisions and camera jumps, recent economy-versus-army investment,
  what allies are doing (pushes, expansions, help pings, or losing ground),
  and what enemies are doing (attacks building up or breaking, raids, and
  enemy tech spotted). It attends over recent steps rather than compressing
  history into a hidden Long Short-Term Memory (LSTM) state, so it can commit
  to a strategic phase—such as pausing economy to reinforce an army push—and
  switch back once the threat or opportunity passes.
- **Strict fog of war:** Only what the team can see or remember on radar
  enters the model; radar blips have position only and never reveal unit type
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).

### 2. When the player acts (zero waiting queue)

- The loop predicts when to take its next action (delay before the next click
  or camera jump) rather than waking only on idle builders or fixed army
  timers.
- If the human speed limit of [ADR 0004](0004-play-under-human-like-limits.md)
  has no click available on the current tick, the loop does not decide or
  queue an order; it waits until a click fits and decides fresh from the live
  board.
- Routine-action difficulty and muscle-memory knobs live in one easy-to-find
  configuration block, tested initially with one fixed 30-40 default set.

### 3. Universal unit selection (same for every unit type)

Every unit type—constructors, rezbots/rezsubs, factories, scouts, land/air/sea
army and commanders—uses one selection step. On each command, the player
either keeps the current selection or selects any subset of owned units
(including unfinished units and mixed groups):

- **Unit-kind selection on screen and by type:** Selecting all units of one
  kind visible in the viewport (a player's most frequent selection gesture)
  and filtering by unit kind (such as artillery vs tanks, AA, fighters or
  rezbots) are first-class selection signals.
- **Manual (`Ctrl+1..9`) and auto (`Alt+1..9`) unit groups:** Because BAR
  replays record the resulting selected unit list rather than hotkey
  assignments, each unit carries its recent group-selection history, and newly
  finished units inherit the group flag of their unit type when the player has
  been selecting that type together—matching BAR auto-groups without inventing
  synthetic hotkey labels.
- Fine-grained small-unit misclick handicaps are omitted for now and may be
  added later as a difficulty parameter.

### 4. Unified BAR command set (1 gesture = 1 click)

All player commands—including all unit retreats (commanders, builders,
rezbots/rezsubs and army) and fighter patrols/interceptions—run through one
command output with no separate retreat sub-bot or per-unit side model once
the unified loop ships:

- **Movement and combat lines (`MOVE`, `FIGHT`, `PATROL`, `ATTACK_GROUND`):**
  Single point or two-point formation drag line, covering army control,
  fighter patrols/interceptions, and all unit retreats.
- **Area circles (`AREA_REPAIR`, `AREA_RECLAIM`, `AREA_RESURRECT`,
  `AREA_GUARD`, `AREA_ATTACK`, `AREA_MEX`, and reclaiming all buildings of a
  given type in an area):** Center plus radius for the whole selected group,
  including clearing old buildings such as wind turbines to make room for
  AFUSes.
- **Single targets (`REPAIR`, `RECLAIM`, `RESURRECT`, `GUARD`, `ATTACK`):**
  Pointer to one visible friendly unit (including reclaiming own buildings),
  enemy/radar target or live wreck.
- **Building (`BUILD`):** Structure type, anchor plus local offset placement,
  facing, and optional line/grid drag.
- **Factory production:** Unit type, click batch (`1x`, Shift `5x`, Ctrl
  `20x`), queueing ahead, and toggling `repeat`.
- **Modifiers, specials and team play:** `Shift` (append vs replace), `STOP`,
  `SELF-DESTRUCT` (such as eco-seat commanders for metal), sharing units with
  teammates ([ADR 0021](0021-share-second-tier-builders-and-pay-for-them.md)),
  and team map pings ([ADR 0017](0017-ping-the-team-about-big-fights.md)).
  Rare specials (`D-Gun`/`MANUALFIRE`, `stockpile`, `CAPTURE`,
  `LOAD`/`UNLOAD`, niche state toggles) follow once the core loop passes live
  play.
- **Free widget upkeep stays outside the loop:** Construction turret
  auto-fight, queue cleanup, build priority and engine internal orders remain
  free widget upkeep ([ADR 0004](0004-play-under-human-like-limits.md)).
  BARb's library provides only engine bridging and terrain/site legality
  helpers.

## Consequences

- **One pipeline and one live-state extraction layer:** Re-simulated format-8
  games already on disk plus decoded `.sdfz` camera broadcasts feed one
  chronological player-gesture dataset, eliminating duplicated builder, army,
  fighter and rezbot pipelines.
- **No separate gesture click-counting rewrite or priority scheduler:** Every
  emitted selection plus command is naturally one player click, and one loop
  decides what to attend to next across economy and army.
- **Early per-capability tracking:** Because one model covers many BAR systems
  at once, every stage reports a per-capability diagnostic scorecard (viewport
  jumps, cold switches, unit-kind and group selection, rezbot and
  building-type area orders, own-building reclaim, eco commander
  self-destruct, factory repeat, commander/builder/army retreats, fighter
  patrols, and eco-vs-army switches) alongside early scripted BAR scenarios
  ([ADR 0019](0019-check-fixed-situations-with-scripted-scenarios.md)) before
  full 8v8 runs against plain BARb.
- **No carry-over of early-game action multipliers:** Imitation starts clean
  from human replays without global early-game action-leverage multipliers,
  which distorted early seat-role specialization.
- **Clean replacement:** The previous split models, holding queue, and
  hand-written sharing rules are discarded rather than kept as a parallel
  fallback.
