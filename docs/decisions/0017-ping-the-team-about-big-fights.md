# 0017. Ping the team about big fights on the map

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The bot plays in teams
([ADR 0006](0006-one-network-decides-building-and-the-army.md)) and says
nothing to them: a teammate cannot tell where its fights go badly, where the
enemy just lost an army, or where a side is open. Players tell each other with
map pings, a marker at a place with a short label, and seldom in chat about a
fight. They ping rarely: 1.7 times a player in 20 minutes, a third of players
at all, and a threat has a ping of the team near it only somewhat more often
than chance, more for the big ones
([`team-pings.md`](../research/team-pings.md)). A bot that pinged every threat
would ping ten times as often as a player and be ignored.

The library already follows every threat to its team from what the team sees
([ADR 0006](0006-one-network-decides-building-and-the-army.md)). The engine
sends an AI's map marker as the marker of the player who hosts the AI: that
player's allies see it, or only spectators when the host spectates.

## Decision

Each bot pings its allies on the map about its big fights, on unless the AI
option `team_pings` is off, with the army model on or off:

- **What it says:** "Bot: Need help" as soon as a fight goes badly while it
  goes on: the enemy seen there now at least twice the bot's army there, the
  bot has started to lose there (500 metal), and the fight is on course to be
  big (3,000 metal of enemy army seen now; 94% of the bot's fights in that
  state ended big) or is big and the bot has lost more there than the enemy.
  "Bot: Held here" where a big fight ended with the enemy's losses at least
  twice the bot's (and at least 1,500); "Bot: Lost here" where one ended with
  the bot's losses at least twice the enemy's (and at least 2,500). "Bot:"
  comes first because the engine shows a marker as its host's: teammates of a
  human host must tell the bot's pings from the host's. A fight is the events
  of a threat of ADR 0006 at one place (within 1,000 map units), until 30 s
  after its latest; it is big when the most enemy army seen there, the value
  lost there and the enemy's value seen destroyed there add up to 5,000 metal,
  about one of a player's fights in five.
- **What it knows:** only what the team saw: its own losses, the enemy army in
  sight, and the enemy destroyed in its sight or radar of a type it saw.
- **Map pings, not chat:** a marker points at the place, and players use
  markers for this.
- **It must not spam:** at most one "Need help" and one closing ping a fight,
  30 s between two pings of a bot (but for how a fight ended after the bot
  asked for help with it), two pings in any minute for an ally team, no ping
  of a fight a teammate's bot pinged the same way within 1,500 map units and 2
  minutes (the first wins), and none before 2:00. The bots of a process share
  their team's pings.
- **Never to the enemy:** a bot pings only when its host plays on its ally
  team or spectates, as the start script says.

## Consequences

- One line per ping and per held-back ping in the engine log, and
  `reason8 bot check` counts them per team
  ([`in-game.md`](../reference/in-game.md#pinging-the-team)).
- The library follows threats whenever pings are on, also without the army
  model: its unit classes then come from the engine's unit defs.
- A marker shows under the hosting player's name; the "Bot:" in its label says
  whose it is.
- In a game hosted by a spectator, as the evaluation's are, only spectators
  and the replay see the markers.
- Pings are not actions of the budget of
  [ADR 0004](0004-play-under-human-like-limits.md): a few a game do not change
  what the bot can do.
- Revisit when players can be asked whether the pings help, when the bot plays
  with people on a server, or when it answers what its allies ping.
