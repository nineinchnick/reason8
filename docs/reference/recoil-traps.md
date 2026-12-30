# Traps to check before a review

The engine, BARb and Python each behave in ways that look right in the code
and are wrong in a game or a score. Before asking for a review of C++ in
`ai/native/`, or of Python that checks or scores games, go through the list
for that side. Each item is a rule to hold the change to.

## Recoil and BARb, in C++

Changes of owner
: `EVENT_UNIT_CAPTURED` comes on every change of owner, gifts included, but
  only to the old team's AI: the engine sends it before the unit's ally team
  changes. No AI is told that an ally lost a unit.
: `EVENT_UNIT_GIVEN` for a unit from outside the ally team goes to every AI of
  the receiving side. Compare the event's `newTeamId` with your own team
  before counting the unit as yours.

Sight and death
: `Unit_getHealth` gives -1 for an enemy out of direct sight, and can give
  less than zero for one in sight that was overkilled or is crashing. Test
  sight with `Unit_getTeam >= 0`, never `health >= 0`.
: A destroyed unit stays listed through its death. In sight, no health means
  dead, except for a shot-down aircraft, which is neutral while it falls
  (`ShownDestroyed` in `EnemyUnits.h`).
: `EVENT_ENEMY_DESTROYED` comes only to a team that has the unit in sight or
  on radar as it is destroyed. A unit can leave both earlier in that very
  frame: the team is told it left and never that it died. In the state export,
  a leaving in the frame of a destruction was written before it.

Ground
: `Map_getElevationAt`, the height maps and the slope map show the ground as
  it is now, out of sight too. Use it only where `SightMap` shows it in sight,
  and the ground as the game began elsewhere (`CarriesAsKnown` in
  `WayOutOrder.h`).

Positions
: `Unit_getPos` gives the middle of the model, off by the radar error for a
  blip. A footprint lies around the unit's base: snap a structure's position
  with `OnBuildGrid`, which holds while the middle is less than 4 map units
  off.

New frames
: BAR keeps a new frame neutral until shortly after 5% of it is built, and
  `getFriendlyUnits` leaves neutral units out. Use `FriendlyUnitsAndFrames`.

Resigning
: With `comm_merge`, a bot can hand over its team and resign mid-game.
  `CCircuitAI::Resign` leads to BARb deleting its managers, while
  `EVENT_UPDATE` keeps coming. Check `circuit->IsInitialized()` before a hook
  touches them.

Commands
: Each command topic has its own struct, and the structs are unrelated types.
  Read a command through the struct of its topic. Do not cast it to
  `SStopUnitCommand` because the first fields match.

Ids
: The engine gives the id of a destroyed unit or feature to a new one. End
  state kept by id with the life it belongs to, and tell two lives apart by
  more than the id.

Start scripts
: Read them as the engine does (`gamedata/parse_tdf.lua`): a section name
  keeps its whitespace, sections of one name under different parents stay
  apart, and a value can hold `{` or `}`.
: Teams are `GAME\TEAM0` to `GAME\TEAM254` only. The engine closes gaps in
  their numbers, so a script's number need not be the team's number in the
  game.

## Checking and scoring games, in Python

Types
: `isinstance(True, int)` is true. Where a number is expected from a file,
  refuse `bool` explicitly.

How a game ended
: Check the raw JSON end records before converting them: the tables keep one
  and cast its values. Refuse a second record, missing or null winners, a
  winner named twice and a negative frame.
: The exporter also writes `shutdown` when a game is cut short. A `shutdown`
  end counts only at the game's time cap.

What played
: Compare, for each role, the files the games installed with the files every
  team logged as loaded. A general is two files, its network and its manifest:
  two generals can share the network and differ in retreat trees.

One log, one reading
: `bot check` and `eval scoreboard` read the same event file. Both must parse
  team ids and governor modes alike, and refuse a team id that is not an
  integer or a mode they do not know. The library plays an unknown
  `command_budget` as `defer` and writes a `command_budget_unknown` notice.

Asked for and played
: An option in the start record does not prove its effect. Check the notices
  (`no_reaction_delays`, `inputs_on`, `inputs_off`) and the retreat cut in
  force, which from the manifest must be above 0 and at most 1.
: All teams of all games of an arm must have played with the same settings.
