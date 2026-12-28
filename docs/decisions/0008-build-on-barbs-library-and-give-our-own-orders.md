# 0008. Build on BARb's library and give our own orders

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

BARb, the AI that ships with BAR, already plays whole games: pathing,
placement, threat maps, production and army control
([`barb.md`](../research/barb.md)). It is a Skirmish AI: a native library,
CircuitAI, with AngelScript scripts and configs from the game. A learned model
that covers only part of the game still needs something to play the rest. Apex
replaced BARb's army control with its own and lost to stock BARb twice before
reverting ([`related-work.md`](../research/related-work.md)).

We compared the ways to get a model's decisions into a running game
([`in-game.md`](../reference/in-game.md#options-tested-before-the-policy)). A
Lua AI is part of the game archive and sees the whole map; a widget plays a
human's slot, needs a client per bot and loses its network and, at the host's
choice, its right to give orders; a bridge from BARb's scripts to a widget
worked but is a second thing to install and cannot limit commands. A variant
of BARb under its own short name loads next to stock BARb, and our own build
of its library took under 7 minutes on four cores. A command governor of about
200 lines in front of the one engine callback every command goes through holds
the bot to the action budget with no command lost
([`command-governor.md`](../research/command-governor.md)).

BARb decides through managers for builders, factories, the economy and the
army, each keeping a list of tasks and reconsidering them by its own rules.
Orders given as tasks of these managers, with the place and the target left to
them, do not hold past the opening: for construction turrets and rezbots about
30% of a model's orders given so turned into work, and BARb took builders off
their orders
([`whole-game-model.md`](../research/whole-game-model.md#the-whole-game-models-orders),
[`context.md`](../research/context.md#orders-that-turn-into-work)).

## Decision

Reason8 is a Skirmish AI with the short name `Reason8`, built by
`reason8 bot build` from our own build of BARb's library, the game's BARb
scripts and configs for one profile, and the files in `ai/Reason8`. The
library is CircuitAI at the commit the engine pins for BARb, plus our changes
in `ai/native`, built for the engine the AI is installed into: for Linux with
a pinned toolchain, for Windows (`SkirmishAI.dll`) in BAR's own build image.
Our changes are the command governor of
[ADR 0004](0004-play-under-human-like-limits.md), the live state the model
reads (economy, wind, units, first contact, and for the policy the units,
features and metal spots the team has), and the model itself.

The library's model is the neural policy of
[ADR 0006](0006-one-network-decides-building-and-the-army.md), consulted as
[ADR 0007](0007-how-the-bot-decides-each-idle-builders-next-order.md) says.
There is no other mode: `reason8 bot build` stops without the policy's file,
and an AI folder whose policy cannot be read logs why and leaves every order
to BARb. `reason8 bot build --limits-only` builds `BARbLimited`, stock BARb
under the same limits, with no model in its folder, so BARb decides every
order; it is the fair opponent with the limits on
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)). Where our library
cannot be built, `--library stock` installs the engine's: then BARb decides
every order, under the reaction delays but without the command budget, and the
live state is unknown.

**Models run inside the library via ONNX Runtime (C API)**, with no second
process. Previously the library evaluated custom binary weight files
(`.r8policy`, `.r8army`) in hand-written plain C++, which meant every new
layer (attention, new heads, value networks, terrain encoders) had to be
re-implemented and verified twice. Moving model execution to ONNX Runtime lets
PyTorch export any architecture directly, gives automatic SIMD (AVX2/FMA) and
GEMM acceleration on CPU, and keeps the same PyTorch-generated JSON
test-vector parity check on every build. The neural policy uses `.r8onnx`
bundles exclusively ([`policy-file.md`](../reference/policy-file.md)), while
`.r8army` remains plain C++ until the army model migrates.

**A model's file names the state format of the entities it was trained on, and
the library gives each model the entities of that format**: where units are
and what their health is, as the tables made them from the state export
([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
State format 7 places a unit that moves by the 5 s snapshots and knows no
finished structure's health; format 8 places it each second and knows that
health. The export writes the format from the table the model's samples were
made from, a file that names none is of format 7, and the library refuses a
format it cannot give. There is no AI option for it: a model cannot be played
on inputs it was not trained on by a setting.

**For what our models decide, the bot gives the engine's commands itself**
(build this at this place, repair this unit, reclaim this wreck) instead of
handing tasks to BARb's managers
([ADR 0006](0006-one-network-decides-building-and-the-army.md)). That holds
for every builder and factory the model decides for: the order becomes a task
of BARb's player-controlled type, which BARb's managers leave alone, and the
library sends the commands and follows the order to its end. The library's
helpers stay in use where they only answer questions: whether a site can be
built on, whether a builder can reach a place, the map's metal spots, what is
visible. The policy chooses the place or target among the candidates the game
allows: the target or metal spot it scores highest, the first cell it scores
where BARb's site finder finds a site for any other structure, and it queues
the later orders of a batch in one frame, as a player's drag. Where the policy
sees none of the candidates, a rule chooses behind one interface,
`PlacesAndTargets`: the metal spot players of the position usually take first,
otherwise the nearest candidate the game allows.

**The bot carries out an order as a player would.** A model decides what
players ordered, so the library adds what the order meant and the model does
not say:

- a factory order makes as many units as players' orders of that unit type
  made at that time of the game (`factory_counts.json`), queued as a player
  clicks them, since one order of the model has no count;
- a structure keeps the gap BARb's block masks keep around what blows up
  (metal makers, turbines, defences; none between walls), against the sites
  the bot's orders plan too;
- a structure with no site near the model's place or the builder goes to the
  nearest place where it can stand (water for a shipyard);
- when nothing the model drew can be given, the most likely answer that can be
  given is.

Whatever no model decides yet stays with BARb's manager for it, the army and
unit micro at first, and is replaced the same way when a model for it exists.
The army model of
[ADR 0006](0006-one-network-decides-building-and-the-army.md) is the first
such model for the army, read from `reason8/army.r8army` when the AI's folder
holds one and the AI option `army_control` is `threats`: for the time of an
answer to a threat the library takes the units it chose from BARb's military
manager into a task of BARb's player-controlled type, as BARb's own
`UnitControl` does, gives them their order itself, and hands them back to the
manager's idle units when the threat closes; BARb's manager commands them
otherwise. With `army_control=general` the library takes every mobile unit of
BARb's military manager into one task of the player-controlled type for the
bot's own controller of the army, from the update after BARb gives it its idle
task, and keeps the military manager as its manager, so that BARb's builders
still count the army when they decide on defences. That controller is a
network that may know only some maps and numbers of players. Whether it can
play is settled before the first unit is taken: when it cannot, BARb commands
the army for the whole game, because units taken for a controller that gives
no orders stand still. Units the bot's factories make reach BARb's military
manager as BARb's own do: it takes them by their unit type, not by the order
that made them. The bot hands a layer back to BARb during a game in one case:
after three failed decisions in a row the army general stops, and BARb's
military manager commands the army for the rest of the game. The builders'
layer is never handed back: a builder for which nothing can be given waits and
is decided for again; only a unit the model has no answers for at all is left
to BARb.

**Every game a result is taken from** is checked from its engine log and
recorded replay with `reason8 bot check` first: that the AI loaded cleanly
with a library built for its engine, kept the budget and lost no command, and
that the model decided its builders' orders.

## Consequences

- No change to the game: only the player who adds the bot needs it installed,
  as one folder. The folder is tied to one engine version and one game version
  and rebuilt when either changes; the build stops when a BARb script we
  replace has changed upstream.
- The bot can finish a game while models cover only part of it, but it is not
  fully its own until fights have a model too.
- A change of the tables that changes what a model's entities are needs the
  same change in the library, under a new format number, before a model
  trained on them plays. The library keeps an earlier format while a model of
  it is played: today formats 7 and 8, side by side in `LiveEntities.h`.
- We own what the managers did silently for builders, and handle it in the
  library: a build that started nothing is placed again elsewhere, an order
  ends when its target is gone or its builder idle or stuck, a metal spot,
  site or feature goes to one order at a time, and while the team stalls only
  economy buildings are built at high priority. A learned policy can take over
  any of it.
- Giving the commands ourselves makes a model's orders turn into work (92% of
  those given are carried out) but does not by itself make the bot stronger
  ([`whole-game-model.md`](../research/whole-game-model.md#the-bots-own-commands)):
  the gap is in what the model orders, and the nearest-candidate rule for
  places and targets is not what holds the bot back.
- Carrying an order out as a player would matters more than where the commands
  come from: a factory order with the players' count, BARb's gap between
  structures that blow up, a site where a structure can stand and reclaiming
  trees together raised the policy's built metal at 20:00 from 22% to 56% of
  BARb's, one order a decision
  ([`neural-policy.md`](../research/neural-policy.md#orders-carried-out-as-a-players)).
  What a model's answer leaves out has to be added this way as long as the
  model does not say it.
- A model can read more of what the AI interface gives a team (line of sight
  and radar, enemy units in them, unit queues) by adding a binding in
  `ai/native`.
- A broken AI does not stop the game; the team stands still. That is why the
  check is mandatory.
- We keep a fork of CircuitAI current with the engine: on each engine release,
  move to the engine's BARb commit, carry our changes over and build both
  platforms. Revisit if that costs more than an engine release allows.
