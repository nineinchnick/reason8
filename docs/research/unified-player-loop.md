# Unified player action loop: replay evidence and design

**Verdict:** One unified neural network can represent every player decision in
Beyond All Reason (BAR) through a single human-like loop: choose when to act,
move or zoom the camera viewport, select units of any kind, and issue one
command
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)).
Across 600 balanced 8v8 replays (**8,644,273 human gestures**), **99.63%** of
spatial clicks fall inside the player's decoded camera viewport, **83.90%** of
gestures select a single unit kind, and skill 30–40 players average **40.5
actions per minute (APM)**—confirming that a viewport-centred, unit-kind-aware
player loop matches how humans play BAR.
[Machine-learning terms](../reference/architecture.md#the-terms).

## 1. How the unified player loop works

Every decision follows one loop across the player's whole team: **when to act
next -> camera viewport -> unit selection -> one BAR command
(`1 gesture = 1 click`)**.

- **Direct execution under human speed limits:** Each click executes directly
  at the moment the player decides, with no waiting queue. When the human
  click-rate cap
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md)) has no room
  for a click, the player waits until a click fits and decides fresh from the
  live board. Only free widget upkeep (construction turret auto-fight, queue
  cleanup, build priority, engine internal orders) and engine terrain/path
  legality checks run outside the loop.
- **Viewport, minimap, alerts, and pings:** The player maintains a camera
  viewport (map center and zoom level), learned from the camera broadcasts
  recorded in every `.sdfz` replay
  ([`replay-format.md`](../reference/replay-format.md#document)). Inside the
  viewport, the player sees individual units, buildings, live wrecks, and
  metal spots in detail. Outside the viewport, the player sees a coarse
  minimap (own, allied, visible enemy, and radar presence plus metal spots),
  its own unit groups, standard BAR notifications (enemy spotted, Tier 3 unit
  spotted, unit or commander under attack, nuke warnings), and teammate map
  pings ([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)).
  Strict fog of war and radar rules apply everywhere: radar contacts show
  position without unit type.
- **Strategic memory across decisions:** To commit to a strategy—such as
  pausing economy investment to reinforce an army push, then returning to
  economy once the threat or opportunity passes—the player carries explicit
  memory across recent decisions. Alongside current game time, economy, and
  tech tier (Tier 1, Tier 2, Tier 3), that memory tracks what the player has
  been doing (recent decisions, camera jumps, and economy-versus-army
  spending), what allies are doing (pushes, expansions, help pings, or losing
  ground), and what enemies are doing (attacks building up or breaking, raids,
  and enemy tech spotted). The network attends directly over a window of
  recent steps rather than compressing history into a hidden Long Short-Term
  Memory (LSTM, a recurrent network whose internal state is hard to inspect
  and performed worse in prior work below).
- **Universal unit selection across all unit types:** Constructors,
  resurrection bots and submarines (rezbots and rezsubs), factories, scouts,
  land/air/sea army, and commanders share one selection step:
  - keep the current selection or pick any subset (including unfinished units
    and mixed groups);
  - **on-screen unit-kind selection** (selecting all units of one kind visible
    in the viewport) and **unit-kind filtering** (such as separating artillery
    from tanks, anti-air, fighters, or rezbots);
  - **manual (`Ctrl+1..9`) and auto (`Alt+1..9`) unit groups**, modeled
    through per-unit recent group-selection history plus unit-type continuity
    (newly finished units inherit their type's active group flag, matching BAR
    auto-groups without inventing hotkey labels that replays do not record).
- **BAR command set (`1 gesture = 1 click`):**
  - *Movement and combat lines:* `MOVE`, `MOVE_FORMATION`, `FIGHT`,
    `FIGHT_FORMATION`, `PATROL`, `ATTACK_GROUND` — covering army movement,
    fighter patrols and interceptions, and all unit retreats (commanders,
    ground builders, rezbots/rezsubs, and army units).
  - *Area circles:* `AREA_REPAIR`, `AREA_RECLAIM`, `AREA_RESURRECT`,
    `AREA_GUARD`, `AREA_ATTACK`, `AREA_MEX`, and reclaiming all buildings of
    one type in an area (`AREA_RECLAIM_TYPE`, such as clearing wind turbines
    to make room for Advanced Fusion Reactors, or AFUSes).
  - *Single targets:* `REPAIR_TARGET`, `RECLAIM_TARGET` (including
    `RECLAIM_OWN_BUILDING`), `RESURRECT_TARGET`, `GUARD_TARGET`,
    `ATTACK_TARGET`.
  - *Building and production:* `BUILD_STRUCTURE`, `BUILD_DRAG` (line/grid
    drags in one click), `PRODUCE_UNIT` (with queue-ahead and click batch
    size), `FACTORY_REPEAT`.
  - *Modifiers and team play:* `Shift`, `STOP`, `WAIT`, `SELF_DESTRUCT` (such
    as eco-seat commanders for metal), `SHARE_UNITS` (giving units to
    teammates), and `PING` (map markers). Rare specials (`D-Gun`/`MANUALFIRE`,
    `stockpile`, `CAPTURE`, `LOAD`/`UNLOAD`, niche unit toggles) fit the same
    interface as follow-up commands.
- **Difficulty and muscle-memory parameters:** Skilled human players automate
  routine actions (such as auto-group recalls and habitual macro clicks) so
  they spend less cognitive capacity on them. Explicit difficulty parameters
  (skill band, click-rate caps, and routine-action attention cost) live in one
  configuration block, tested with one fixed default set (the 30–40 skill
  band) initially. Small-unit click-precision handicaps are left for later
  difficulty knobs.

## 2. Prior art: what we keep and what we skip

From [`replay-learning.md`](replay-learning.md):

- **Keep:** AlphaStar's single-gesture loop (timing, selection, and command
  chosen together—TStarBot-X lost half its effective actions when it split
  selection and command into two separate steps); AlphaStar Unplugged's
  attention over recent steps instead of Long Short-Term Memory (LSTM)—in
  Unplugged, attention over past steps beat both a memoryless model and an
  LSTM (89% vs 84% vs 70% against StarCraft II's `very_hard` bot); OpenAI
  Five's anchor-plus-local-offset placement instead of a whole-map pixel grid;
  and imitation on human replays first before outcome-driven learning
  ([ADR 0005](../decisions/0005-start-from-human-replays-then-learn-by-playing.md)).
- **Skip (and why):** AlphaStar's 55-million-weight size and 256×256 whole-map
  output grid (too slow for Reason8's 50 ms single-thread CPU budget inside
  the game via Open Neural Network Exchange, or ONNX, Runtime; we target a
  compact 1–3 million weight network running under 15 ms on CPU); AlphaStar's
  sequential 64-unit pointer loop (BAR players routinely command 50–200 units
  at once, so we score all candidate units in parallel in one pass); and
  multi-agent league self-play (requires hundreds of GPUs and is unnecessary
  for building a fun, challenging 8v8 player against plain BARb and in human
  lobbies).

## 3. Replay evidence from 600 balanced 8v8 games

All **5,520 / 5,520** re-simulated format-8 games have their raw `.sdfz`
replays on disk. On a balanced 600-game sample (200 per map across All That
Glitters, Rosetta, and Supreme Isthmus, split 480 train / 60 validation / 60
test), decoding both pre-August-2026 16-bit (`CustomPackF16`) and August-2026+
14-bit (`CustomPackF14`) camera broadcasts produced **8,644,273 human
gestures** with zero camera timing leaks:

| Measurement                                           |                                     Result |
| ----------------------------------------------------- | -----------------------------------------: |
| Spatial clicks inside the player's camera viewport    |                                     99.63% |
| Gestures selecting one single unit kind               |                                     83.90% |
| Gestures repeating the previous selection             |                                     56.91% |
| Camera future leaks (`cam_frame > command_frame - 1`) |                                          0 |
| Skill 30–40 APM (mean / median / 90th pct, 2,259)     |                         40.5 / 39.3 / 59.0 |
| Top `AREA_RECLAIM_TYPE` targets                       | `armwin`, `armsolar`, `corsolar`, `corwin` |

These numbers establish three design constraints directly from human play:
nearly every spatial order targets inside the active camera viewport, over
four in five selections target a single unit kind, and players frequently
reclaim fields of their own wind turbines and solar collectors by building
type to clear space for higher-tier energy.
