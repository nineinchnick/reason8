# The general's forward tilt: lane outcomes, their noise and the tilt's scale

## Summary

**One player's lane outcome over a 3-minute block is too noisy to see a small
effect of the tilt in about 100 games.** In 24 full games of Reason8 against
BARbLimited, the change of a player's extractor lead in its lane spreads by
3.05 extractors after the team's constant for the block is taken out. With β
drawn from 0 to 3 for every player and block, the effect of β = 3 against β =
0 has a standard error of 0.32 extractors in 24 games. **An effect of 0.1
extractors per player-block takes about 1,950 games to find (80% power), and
about 960 games before a 95% interval fits within ±0.1.** In 100 games the
smallest effect found is 0.44 extractors per player-block, about 21 per team
and game, two fifths of the 53 a team has at 10:00. The stop rule's fail band
of ±0.1 cannot be reached in the 60-160 explore games planned: their interval
is ±0.40 wide at 60 games and ±0.24 at 160.

**The tilt's scale is 2.40.** At that scale β = 2 puts 10.0% of the army's
metal on the enemy half 60 s later from the army as the live controller left
it, and 14.3% from the state where every army stands at its start; β = 3 puts
16.1% and 21.4% there.

What can be used from it:

- **The outcomes.** `tools.army_lane_outcomes` gives every player-block's lane
  outcomes from a game's state export in about 0.2 s a game, built metal equal
  to the evaluation's at every team, and the β the library drew.
  `tools.army_tilt_effects` fits the regression and gives the stop rule's
  verdict.
- **Clustering is mild.** Resampling whole games gives the same error as
  drawing β again over the same games (0.33 against 0.32), and the variance is
  1.6 times that of independent blocks, not the 3 the design assumed. The
  blocks of one player go together little (correlation 0.06).
- **No measure here is much less noisy for its size.** Each one's standard
  error in 24 games is about a tenth of its spread. Fewer extractors are
  counted in the home lane alone (σ 2.21, 800 games for 0.1), but a forward
  push gains its extractors outside it. What the state predicts (the lead at
  the block's start, the last block's change) takes out 2% of the spread.
- **Two arms instead of four** (β of 0 or 3 only) halve the games: about 980
  for 0.1, 0.31 extractors per player-block in 100 games.

## The outcomes

Each player and block of 3 minutes from 1:30, the last one ending by 19:30
(the general plays to 18:00), is judged from the block's start to 60 s after
its end. The full state is read, what no team saw too: it gives the reward and
never becomes an input. The SQL is in `tools/sql/army_outcomes`.

Lane
: The 1,024-unit cells nearer the player's start than any teammate's (its home
  lane), and the cells where its army held at least 10% of its metal at some 5
  s snapshot of the block. Army means the army classes without scouts.

`extractors_change`
: Primary. The change of the player's side's finished extractors less the
  enemy side's, in the lane. Structures come from the life events (the
  export's `units` table holds only units that move or are being built).

`exchange_metal`, `destroyed_metal`, `lost_metal`
: The metal of finished units destroyed in the lane, the enemy's less the
  player's side's. Units their own side reclaimed are left out.

`held_change`
: Recorded, not rewarded. The change of the cells of the lane where the
  player's side has finished structures and the enemy none, less the enemy's.

`commanders_killed`, `commanders_lost`, `result`
: Checks: commanders destroyed anywhere while the block is judged, and the
  game's result per player.

`built_metal_10`, `built_metal_20`, `side_metal_*`, `enemy_metal_*`
: The metal of a player's finished units standing at 10:00 and 20:00, and its
  side's and the enemy side's: equal to `reason8 eval fights`' built metal at
  every team of a checked game.

`forward_share`
: The share of the player's army metal past 60% of the way to the enemy, over
  the block's snapshots: the stop rule's mechanics.

## The noise, in games without a tilt

The regression is the design's: the lane outcome is a constant for the team
and block, one effect per β level against β = 0, and a spillover times the
mean β of the teammates whose home lanes touch the player's. A placebo draws β
at random over games that had none, 200 times; the spread of the effect of β =
3 is its standard error.

Reason8 against BARbLimited, 24 full games, 1,152 player-blocks of Reason8:

| Outcome                  |     σ | Same player | SE, placebo | SE, resampled | Design effect | Seen in 100 games | Games, 0.1 at 80% | Games, ±0.1 |
| ------------------------ | ----: | ----------: | ----------: | ------------: | ------------: | ----------------: | ----------------: | ----------: |
| `extractors_change`      |  3.05 |        0.06 |       0.322 |         0.328 |          1.61 |              0.44 |             1,952 |         957 |
| with the state's two     |  2.98 |       -0.06 |       0.317 |         0.323 |          1.63 |              0.43 |             1,889 |         926 |
| `home_extractors_change` |  2.21 |        0.11 |       0.206 |         0.218 |          1.26 |              0.28 |               802 |         393 |
| `held_change`            |  2.01 |        0.20 |       0.205 |         0.191 |          1.50 |              0.28 |                 - |           - |
| `exchange_metal`         | 1,696 |        0.09 |         160 |           153 |          1.28 |               219 |                 - |           - |

- σ is the spread of one player-block after the team-block constant (4.32
  before). "Same player" is the correlation of two blocks of one player; the
  blocks of one game add up to zero after the constants, so their correlation
  is not a measure here.
- The design effect is the placebo's variance over that of independent blocks
  with the same σ. The spillover term, correlated with the player's own β
  within a team-block, is most of it: without it the placebo's error is 0.274
  (design effect 1.16), and a quarter fewer games are needed.
- Games are counted at 48 player-blocks a game (8 players, 6 blocks), as in
  the 20.5-minute explore games.

What it can hide:

- The games used BARb's army, not the general's dispatcher. A general that
  moves more could make the lanes noisier.
- The same measures in Reason8 against stock BARb are noisier (σ 4.04, 3,414
  games for 0.1), and BARbLimited's own blocks alike (σ 3.41, 1,982).
- The 36 army-drift games of 10:30 hold 2 blocks a game. Per player-block they
  are as noisy (σ 3.7-4.3).
- If a block's gain carries into the next block, a draw per block credits part
  of it to the next block's β. A draw per player and game would catch it, at
  the same noise per block.

## The tilt's scale

The general trained with the at-home state in 30% of its examples (`home` of
[`army-general.md`](army-general.md)) was run on the CPU on the 34,137
held-out moments. Each cell's score at 60 s gets β times the scale times its
way to the enemy before the shares are made to add up to one again, as the
library's dispatcher does. The scale is the one at which β = 2 puts 10% of the
army's metal on the enemy half, over minutes 2-10.

| State                                   | Moments | Players | Scale |
| --------------------------------------- | ------: | ------: | ----: |
| As it was                               |  17,977 |    7.1% |  1.23 |
| Every army at its start                 |  17,977 |    7.1% |  1.34 |
| As the live controller left it (chosen) |  15,473 |    6.7% |  2.40 |

The scale is the live layouts': they are the states the bot reaches, and the
at-home state is their extreme. The at-home state was rebuilt on these moments
as in `army-general.md`; the `army-anchor` states are those of the destination
network and are not the general's inputs.

At 2.40, share of the army's metal on the enemy half 60 s later, minutes 2-10:

| State        | Players |  β=0 |  β=1 |   β=2 |   β=3 |
| ------------ | ------: | ---: | ---: | ----: | ----: |
| Live layouts |    6.7% | 3.4% | 6.0% | 10.0% | 16.1% |
| At home      |    7.1% | 6.3% | 9.5% | 14.3% | 21.4% |
| As it was    |    7.1% | 6.7% | 9.9% | 14.2% | 20.2% |

By map and minute, live layouts:

| Map               | Minute | Players |  β=0 |   β=1 |   β=2 |   β=3 |
| ----------------- | -----: | ------: | ---: | ----: | ----: | ----: |
| All That Glitters |      2 |    2.5% | 3.6% |  6.8% | 11.7% | 18.5% |
| All That Glitters |      4 |    2.5% | 0.7% |  1.6% |  3.9% |  8.0% |
| All That Glitters |      6 |    3.1% | 1.7% |  2.8% |  4.6% |  7.9% |
| All That Glitters |      8 |    6.6% | 3.6% |  6.0% |  8.7% | 12.2% |
| All That Glitters |     10 |    5.7% | 3.5% |  5.4% |  8.0% | 11.7% |
| Rosetta           |      2 |   10.4% | 5.0% | 10.4% | 18.4% | 28.2% |
| Rosetta           |      4 |    3.8% | 3.1% |  5.5% |  9.5% | 16.3% |
| Rosetta           |      6 |    4.1% | 2.6% |  4.8% |  8.5% | 14.8% |
| Rosetta           |      8 |    8.2% | 1.8% |  3.7% |  7.0% | 12.3% |
| Rosetta           |     10 |    5.1% | 3.2% |  6.0% | 10.1% | 16.0% |
| Supreme Isthmus   |      2 |    6.4% | 6.6% | 12.2% | 21.0% | 31.7% |
| Supreme Isthmus   |      4 |    7.8% | 3.9% |  6.9% | 12.2% | 21.0% |
| Supreme Isthmus   |      6 |   12.4% | 4.8% |  8.0% | 12.6% | 19.2% |
| Supreme Isthmus   |      8 |   13.6% | 5.7% |  8.8% | 13.4% | 20.2% |
| Supreme Isthmus   |     10 |   15.2% | 5.4% |  9.4% | 14.9% | 22.2% |

- β = 3 passes the mechanics' 5% on every map in minutes 6-10 offline. Whether
  the dispatcher moves the army where the shares say is for the games.
- The tilt is even across maps, but players' forward share is not: on All That
  Glitters β = 2 puts more forward than players do, on Supreme Isthmus about
  as much from minute 6. At minute 2 every map's β = 2 is above players'.
- Players' share on these moments is 6.7-7.1%, below the 10% the scale aims
  at. At β = 1 the general already puts about players' share forward.
