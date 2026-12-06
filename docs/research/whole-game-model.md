# The builders' model for the whole game

## Summary

A model trained on every order of the first 20 minutes predicts the next order
for an idle builder over the whole game clearly better than the model trained
on the openings and the n-grams, but on the opening alone it is a little worse
than the openings' model, and its file is three times as large. On the 285
held-out games, `builder_v2` gets 61.8% of the steps right (top-1) over the
first 20 minutes, against 56.9% for `builder_v1`, which was trained on the
openings only, and 50.8% for the best n-gram. It is better than `builder_v1`
from the fourth minute on and gains with the game: 66.3% in minutes 16 to 20,
where `builder_v1` falls to 53.5%. On the first 30 steps of the openings,
where `builder_v1` was scored, it gets 60.8% against 62.3%, 1.5 points less.
Skill adds nothing measurable (+0.0 points). The file is 221 MB of JSON with
489 classes and 868,692 nodes, against 73.5 MB for `builder_v1`.
[Machine-learning terms](../reference/architecture.md#the-terms).

More training games still help, but less with each doubling: on validation
from 60.0% with 150 games to 61.9% with 1,200, +0.4 points for the last
doubling. 1,200 games, half the training split, are as many as fit in the
GPU's 24 GB. Leaving out the three inputs the bot cannot give as players did
costs 0.7 points over the whole game, all of it on orders sent by widgets; on
clicked orders and on the openings it costs nothing.

What can be used:

- `builder_v2` was the model the bot played for the whole game until the
  neural policy replaced it. Its files and the trees' code are gone; the
  definition of the inputs and answers the policy shares was taken from its
  file, and its inputs are in
  [`context-dataset.md`](../reference/context-dataset.md#the-inputs).
- The whole-game decision table `context_v3`
  ([`context-dataset.md`](../reference/context-dataset.md)) holds the
  openings' orders unchanged, so models of the openings and of the whole game
  are scored on the same rows.
- More training games would still help a little; training on all of them needs
  the CPU, a share of each game's steps, or fewer classes.
- Of the three inputs the bot cannot give as players did, none is worth
  keeping; `step_idx` is the next to drop if the bot's counts drift from
  players'.

Recorded in
[ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)
and
[ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md).

## The table

`reason8 context build` takes every build order and job given to builders in
the first 20 minutes of each re-simulated game, or until the game ended (944
of the 2,991 games did), from the state format 7 re-simulation of the context
sample (`data/state-v7`). The opening dataset still gives the players, their
columns and the splits by game; the build orders after the opening are taken
from the commands by the same numbering, and those up to each opening's end
must equal the opening dataset's, so the opening part (`in_opening`) is the
same orders as before. On the validation split all 934,359 rows of
`context_v2` are in `context_v3` with the same answers, frames, builders and
state; only the start positions differ, which `context_v2` took from the
replay's last start pick and `context_v3` from where the commander was created
(1.7% of its rows have another position).

The table has 35.5 million rows for 2,991 games, 27.1 million decisions and
8.0 million steps (2,700 per game, 168 per player), four times as many as the
openings. 30% of the decisions are in the openings. Jobs are half the
decisions in the first four minutes, 30% in minutes 8 to 12 and 63% in minutes
16 to 20, when widgets repair and reclaim. The unit types counted as inputs
are the opening's 79 and 80 more that make up 99% of the orders of the whole
span: 161 and `other`.

## The model

`builder_v2` has the inputs of `builder_v1` without the three the bot cannot
give as players did ([below](#the-inputs)), with the new table's unit types:
the order history of one step, the builder, the game time, the economy, its
own units, build power and skill, 510 inputs. It is trained like `builder_v1`
(XGBoost, depth 6, 100 rounds, the order view, classes of at least 20 steps),
on 1,200 of the 2,407 training games, drawn with seed 0. `builder_v2_no_skill`
is the same without skill.

The commands, `reason8 model train` and `reason8 model score`, were removed
with the trees; to run them again, check out a commit from before. The state
they read, `data/state-v7`, and the table `context_v3` are no longer kept:

```sh
uv run reason8 context build --state-dir data/state-v7     # -> data/datasets/context_v3/
uv run reason8 model train --table data/datasets/context_v3 --out data/models/whole_game
uv run reason8 model score data/models/builder_v1.json data/models/whole_game/builder_v2.json \
    data/models/whole_game/builder_v2_no_skill.json \
    --table data/datasets/context_v3 --split test --reference builder_v1
```

Every step of every player is scored, not only the first 30 of each opening,
with the protocol of
[ADR 0016](../decisions/0016-evaluate-on-held-out-games.md) and the mask of
ADR 0007, against n-grams trained on the steps of the training games. The
probabilities are XGBoost's, from the model saved next to each file, which the
file matches to within 3.2 × 10⁻⁶. `builder_v1` reads the new table with its
own 79 unit types, the others counted as `other`, as its table counted them:
on the openings it scores 62.3% here, as on its own table (62.2%).

### Scores

On the test split, 285 games and 773,483 steps in the order view; "clicked"
are the 464,443 steps a player clicked rather than a widget sent:

| model                             | orders  | top-1             | top-3             | log-loss            | top-1 vs `builder_v1` |
| --------------------------------- | ------- | ----------------- | ----------------- | ------------------- | --------------------- |
| repeat the previous step          | all     | 47.2% (46.8–47.5) | 66.8% (66.4–67.2) | 2.142 (2.128–2.155) |                       |
| trigram, faction                  | all     | 50.9% (50.6–51.4) | 75.3% (75.1–75.6) | 1.721 (1.707–1.734) |                       |
| 4-gram, faction, map and position | all     | 50.8% (50.4–51.2) | 76.5% (76.2–76.7) | 1.888 (1.870–1.906) |                       |
| `builder_v1`                      | all     | 56.9% (56.6–57.3) | 80.8% (80.6–81.1) | 1.488 (1.473–1.502) |                       |
| `builder_v2`                      | all     | 61.8% (61.4–62.2) | 85.2% (85.0–85.4) | 1.196 (1.185–1.207) | +4.9 (+4.6 to +5.1)   |
| `builder_v2_no_skill`             | all     | 61.8% (61.4–62.2) | 85.2% (85.0–85.4) | 1.198 (1.187–1.209) | +4.9 (+4.6 to +5.1)   |
| 4-gram, faction, map and position | clicked | 40.0% (39.6–40.4) | 69.0% (68.7–69.4) | 2.370 (2.349–2.391) |                       |
| `builder_v1`                      | clicked | 43.5% (43.1–43.9) | 73.5% (73.1–73.8) | 1.964 (1.941–1.988) |                       |
| `builder_v2`                      | clicked | 50.3% (50.0–50.7) | 80.0% (79.8–80.3) | 1.535 (1.523–1.547) | +6.8 (+6.6 to +7.1)   |
| `builder_v2_no_skill`             | clicked | 50.2% (49.9–50.6) | 79.9% (79.7–80.2) | 1.539 (1.527–1.550) | +6.7 (+6.5 to +7.0)   |

In the builder view (972,407 rows, one per builder an order went to)
`builder_v2` gets 61.4% and `builder_v1` 55.4%. The mask removes 0.8% of
`builder_v2`'s probability, 3.0% of `builder_v1`'s, which has never seen most
builders of the later game.

### By game minute

Top-1, order view, test split:

| model                             | 0–4 (183,731)     | 4–8 (166,516)     | 8–12 (158,839)    | 12–16 (141,049)   | 16–20 (123,348)   |
| --------------------------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| repeat the previous step          | 39.5% (39.1–39.8) | 47.0% (46.5–47.5) | 48.6% (47.9–49.3) | 50.3% (49.6–51.1) | 53.4% (52.7–54.1) |
| trigram, faction                  | 49.3% (48.9–49.7) | 49.5% (48.9–50.1) | 51.2% (50.5–51.9) | 51.7% (51.0–52.5) | 54.2% (53.5–54.9) |
| 4-gram, faction, map and position | 51.5% (51.0–51.9) | 48.9% (48.3–49.4) | 50.2% (49.5–50.9) | 50.7% (49.9–51.6) | 53.2% (52.4–53.9) |
| `builder_v1`                      | 61.2% (60.7–61.6) | 57.9% (57.4–58.5) | 56.7% (56.0–57.3) | 53.5% (52.8–54.2) | 53.5% (52.8–54.4) |
| `builder_v2`                      | 59.8% (59.4–60.3) | 59.2% (58.7–59.7) | 61.8% (61.2–62.4) | 63.5% (62.8–64.2) | 66.3% (65.6–66.9) |

Log-loss, the same steps:

| model                             | 0–4   | 4–8   | 8–12  | 12–16 | 16–20 |
| --------------------------------- | ----- | ----- | ----- | ----- | ----- |
| 4-gram, faction, map and position | 1.605 | 1.904 | 1.952 | 2.052 | 2.018 |
| `builder_v1`                      | 1.124 | 1.364 | 1.505 | 1.769 | 1.857 |
| `builder_v2`                      | 1.169 | 1.260 | 1.212 | 1.199 | 1.123 |

- **`builder_v1` is better in the first four minutes**, by 1.4 points, and
  falls to the n-grams' level after minute 12, where it has seen no orders.
  `builder_v2` gains with the game; the later steps are easier for every
  model, more of them repeats of widgets' jobs.
- **On the openings' first 30 steps** (129,059 steps, the protocol
  `builder_v1` was scored with) `builder_v2` gets 60.8% (60.3–61.2) and 1.128
  nats against 62.3% (61.8–62.7) and 1.072: −1.5 points (−1.7 to −1.3). It has
  half the training games of `builder_v1` and spends its trees on the whole
  game; on validation the openings gain 1.7 points from 150 games to 600 and
  0.2 more to 1,200.

### By kind of builder

Top-1, order view, test split:

| model                             | commander (194,542) | factory (107,893) | construction (311,027) | tower (100,127)   | other (59,269)    |
| --------------------------------- | ------------------- | ----------------- | ---------------------- | ----------------- | ----------------- |
| 4-gram, faction, map and position | 51.1% (50.5–51.6)   | 39.9% (39.2–40.6) | 41.0% (40.2–41.8)      | 76.9% (76.3–77.4) | 77.5% (76.7–78.4) |
| `builder_v1`                      | 57.7% (57.1–58.2)   | 37.8% (37.1–38.5) | 50.0% (49.4–50.5)      | 84.6% (84.1–85.2) | 79.3% (78.5–80.3) |
| `builder_v2`                      | 58.1% (57.6–58.7)   | 45.7% (45.1–46.3) | 57.3% (56.7–57.9)      | 88.7% (88.3–89.1) | 81.9% (81.2–82.6) |

Over the whole game construction units give 40% of the steps, the commander
25%, factories 14% and construction turrets 13%. `builder_v2` gains most for
factories (+7.9 points over `builder_v1`) and construction units (+7.3), whose
later orders `builder_v1` never saw, and least for the commander (+0.5), whose
orders are mostly in the opening. Factories stay the hardest: 45.7%, only 5.8
points above the 4-gram.

## More games

The same model trained on nested draws of the training games, scored on the
validation split (299 games, 787,217 steps, order view; the openings are their
first 30 steps, 133,469):

| training games | steps     | classes | size   | top-1             | log-loss            | openings, top-1   | training |
| -------------- | --------- | ------- | ------ | ----------------- | ------------------- | ----------------- | -------- |
| 150            | 407,443   | 338     | 81 MB  | 60.0% (59.7–60.3) | 1.303 (1.290–1.316) | 59.3% (58.9–59.7) | 3 min    |
| 300            | 807,429   | 392     | 120 MB | 60.9% (60.6–61.2) | 1.250 (1.239–1.261) | 60.2% (59.8–60.6) | 5 min    |
| 600            | 1,610,112 | 457     | 166 MB | 61.6% (61.3–61.9) | 1.215 (1.205–1.225) | 61.0% (60.6–61.4) | 10 min   |
| 1,200          | 3,215,274 | 489     | 221 MB | 61.9% (61.7–62.2) | 1.194 (1.184–1.203) | 61.2% (60.8–61.5) | 45 min   |

- **Each doubling helps less**: +0.9, +0.6 and +0.4 points (+0.3 to +0.5,
  paired, from 600 to 1,200), and 0.053, 0.035 and 0.022 nats. The 2,407
  training games would likely add a few tenths more.
- **More games bring more classes**, answers seen at least 20 times, and the
  file grows with them and with fuller trees, from 81 MB to 221 MB.
- **1,200 games are the most that fit on the GPU.** A multi-class model keeps
  a gradient for every row and class: 600 games took 15.7 GB of the RTX 4090's
  24, 1,200 took 23.6 GB and trained 4.5 times as long as 600, near the memory
  limit. All training games would need training on the CPU, a share of each
  game's steps (`--step-share`), or fewer classes.

## The inputs

Trained on the same 600 games against the model with the final inputs, on
validation (order view):

| inputs                                | top-1               | log-loss                  | top-1, clicked      | openings, top-1     |
| ------------------------------------- | ------------------- | ------------------------- | ------------------- | ------------------- |
| with the three inputs of `builder_v1` | +0.7 (+0.6 to +0.8) | −0.024 (−0.025 to −0.023) | +0.0 (−0.1 to +0.1) | −0.0 (−0.1 to +0.2) |
| without `step_idx`                    | −0.1 (−0.2 to −0.1) | +0.002 (+0.002 to +0.003) | −0.1 (−0.2 to −0.0) | −0.3 (−0.4 to −0.2) |
| without the `ordered_<type>` counts   | −0.9 (−1.0 to −0.8) | +0.022 (+0.021 to +0.023) | −0.8 (−0.9 to −0.7) | −2.4 (−2.6 to −2.2) |

- **Dropping the three inputs costs 0.7 points, none of it on clicked
  orders.** `decision_index`, the four job counts and the idle build power are
  worth 1.9 points for the commander and nothing measurable on the openings or
  on clicked orders: what they hold is how many orders the player's widgets
  sent, which tells when a widget sends the next one. The bot gives one order
  per decision and has no widgets, so it could not give the values they were
  learned from (ADR 0007). They stay out.
- **`step_idx` is kept**: it is worth 0.1 point, 0.3 on the openings, and the
  library computes it already. Over the whole game it counts a player's steps,
  widgets' included, up to 1,250 in 20 minutes; the bot counts its own orders
  and BARb's, so its value drifts from a player's as the game goes on. It is
  the next input to drop if the bot's games show that drift.
- **The `ordered_<type>` counts are kept**: they are worth 0.9 points, 2.3 for
  factories and 2.4 on the openings, and the bot gives them exactly for its
  own orders.
- The opening's other inputs (the map, the start position and its role) mean
  the same over the whole game and are kept. Nothing else in the inputs is
  specific to the opening.

## In the game

The bot played `builder_v2` for the whole game, past first contact and past
the 20 minutes it was trained on; the library read the file as it is. Nothing
the enemy did was an input: after first contact the model decided from its own
side's state only. What state format 7 would add for that is in
[`policy-table.md`](policy-table.md). The measurements below were made then,
in the bot's library of the time; the bot has since played the neural policy,
whose games against these are in
[`neural-policy.md`](neural-policy.md#in-the-game-against-the-trees).

### The model's bot with and without the limits

**Summary.** Playing the whole-game model for 20 minutes leaves the bot
further behind stock BARb than playing the openings' model until first contact
and handing over to BARb, and the gap grows with the game. With the limits off
the bot has built 83% of BARb's metal value at 10:00 (91% before), 61% at
15:00 (80%) and 39% at 20:00 (70%); with the limits on, 68% at 10:00 (79%). At
4:00 it is 2 to 6 points lower, within or near the intervals. The bot loses
most at the positions that meet the enemy first, where past 15:00 its teams
lose more than they build, far more than when BARb took over. The model
decides without seeing the enemy; by 15:00 the bot has half of BARb's
extractors, few advanced energy buildings, almost no second factory and a
smaller army, and more rezbots and construction turrets.

The bot whose builders the model orders
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md))
against stock BARb, 10 seeds each, 160 pairs of teams, Supreme Isthmus; the
bot's totals as a share of BARb's, with 95% intervals:

- **before**: `builder_v1`, the openings' model, until the team's first
  contact or 8:00, then BARb;
- **now**: `builder_v2`, the model of the first 20 minutes, until 20:00, first
  contact or not, a choice that cannot be given drawn again
  ([`in-game.md`](#the-whole-game-models-orders)).

"Limits off" is `reaction_delays=off` and `command_budget=off`; "limits on" is
the default. 10.5-minute games:

| limits off    | 4:00, before | 4:00, now   | 10:00, before | 10:00, now  |
| ------------- | ------------ | ----------- | ------------- | ----------- |
| metal income  | 82% (79–86)  | 78% (71–85) | 81% (76–85)   | 78% (74–83) |
| energy income | 87% (83–92)  | 82% (79–87) | 81% (77–85)   | 74% (68–82) |
| built metal   | 95% (94–97)  | 93% (91–94) | 91% (89–93)   | 83% (80–87) |
| built energy  | 96% (95–98)  | 94% (92–96) | 87% (86–89)   | 85% (81–90) |
| units         | 82% (79–87)  | 79% (75–83) | 88% (85–91)   | 86% (82–91) |

| limits on     | 4:00, before | 4:00, now   | 10:00, before | 10:00, now  |
| ------------- | ------------ | ----------- | ------------- | ----------- |
| metal income  | 74% (71–77)  | 70% (66–74) | 74% (72–77)   | 60% (56–64) |
| energy income | 72% (70–75)  | 67% (64–71) | 72% (69–75)   | 58% (55–61) |
| built metal   | 90% (88–92)  | 86% (85–88) | 79% (78–80)   | 68% (66–70) |
| built energy  | 90% (89–92)  | 87% (85–88) | 72% (71–74)   | 65% (63–67) |
| units         | 68% (65–70)  | 62% (60–64) | 67% (66–68)   | 58% (56–61) |

20.5-minute games, limits off:

| limits off    | 15:00, before | 15:00, now  | 20:00, before | 20:00, now  |
| ------------- | ------------- | ----------- | ------------- | ----------- |
| metal income  | 69% (66–72)   | 47% (43–52) | 51% (47–56)   | 26% (22–31) |
| energy income | 77% (72–81)   | 50% (46–55) | 68% (62–74)   | 30% (25–35) |
| built metal   | 80% (76–84)   | 61% (57–65) | 70% (65–75)   | 39% (34–43) |
| built energy  | 75% (72–78)   | 61% (57–65) | 64% (60–69)   | 35% (31–39) |
| units         | 83% (79–87)   | 65% (60–70) | 82% (75–88)   | 43% (38–49) |

Built metal at 20:00 by position, limits off:

| faction | position | before         | now          |
| ------- | -------- | -------------- | ------------ |
| Armada  | P1       | 97% (83–112)   | 84% (77–92)  |
| Armada  | P2       | 92% (80–106)   | 60% (44–75)  |
| Armada  | P3       | 74% (58–94)    | 44% (29–58)  |
| Armada  | P4       | 73% (62–84)    | 29% (16–45)  |
| Armada  | P5       | 41% (24–57)    | 6% (3–11)    |
| Armada  | P6       | 43% (33–53)    | 8% (3–13)    |
| Armada  | P7       | 109% (89–133)  | 33% (14–54)  |
| Armada  | P8       | 78% (66–94)    | 70% (58–83)  |
| Cortex  | P9       | 95% (82–108)   | 69% (57–84)  |
| Cortex  | P10      | 115% (103–128) | 76% (58–103) |
| Cortex  | P11      | 65% (57–72)    | 37% (28–47)  |
| Cortex  | P12      | 71% (57–89)    | 21% (10–33)  |
| Cortex  | P13      | 8% (5–13)      | 10% (5–16)   |
| Cortex  | P14      | 30% (14–52)    | 15% (6–30)   |
| Cortex  | P15      | 80% (64–97)    | 17% (6–36)   |
| Cortex  | P16      | 76% (67–88)    | 67% (53–82)  |

- **The bot did not get closer to BARb; it fell further behind.** Every
  measure is lower than before at every time; built metal clearly so from
  10:00 on, and every measure from 15:00 on. With the limits on the gap at
  10:00 is 11 points of built metal.
- **The model's teams lose what they built.** Their built metal is 8,729 at
  15:00 and 8,014 at 20:00, while BARb's grows from 14,361 to 20,789: built
  metal counts the finished units a team still has. With BARb taking over at
  contact the bot's teams still grow, from 11,225 to 13,720.
- **The positions that meet the enemy first fall.** At 10:00 Armada P5 and
  Cortex P13 are at 52% and 49% (73% and 71% before); by 20:00 P4 to P7 and
  P12 to P15 are at 6 to 33%. P13 is lost either way, at 8 to 10%. P1, P8, P9
  and P16 stay at 67 to 84%.
- **What it has at 15:00**, the mean of the teams, against BARb's: 3.1
  extractors (6.0), 0.2 advanced solar collectors (2.4), 0.3 radars (2.0),
  0.03 vehicle plants (0.38) and almost no vehicles, 6.6 construction units
  (5.4), 3.9 rezbots (1.7), 4.5 construction turrets (2.7) and 0.86 commanders
  (1.04). Of the model's choices in 20 minutes, 396 were a factory. What the
  model orders past the opening is builders and jobs, without the extractors,
  army and second factory BARb builds against an enemy it sees and the model
  does not.
- **Load and memory are not the cause.** Each engine's peak memory is 6.07 GB
  against 6.02 GB, and the model's 1.7 ms per decision is about 12 s per
  20-minute game ([`in-game.md`](#loading-and-deciding)).

The comparison for changes to the bot is `reason8 eval games` with these
options, reported at 10:00, and at 15:00 and 20:00 from 20.5-minute games.

### The whole-game model's orders

`test_trees` below was the test program of the library's evaluator of the
trees.

**Summary.** The bot played `builder_v2` for 20 minutes past first contact
without errors, and every team keeps deciding until 20:00, but past the
opening only about half the decisions turn into work. In the first four
minutes 84% of the decisions are carried out; from minute 4 on, 44 to 51%,
with 31 to 38% left to BARb and 17 to 19% ending at once. Commanders',
construction units' and factories' orders are carried out 79 to 99% of the
time and are never left to BARb since a choice that cannot be given is drawn
again. Construction turrets and rezbots, whose answers are all jobs, make 69%
of the decisions: their jobs usually have nothing to do, and 62% of the
turrets' and 43% of the rezbots' decisions fall to BARb. The file of 221 MB is
read in 6.4 to 8.1 s, its arrays take 28.5 MB, and a decision 1.7 ms.

20 games of 20.5 minutes on Supreme Isthmus, seeds 1 to 10, 160 Reason8 teams
against stock BARb, the human-like limits off
([`evaluation.md`](#the-models-bot-with-and-without-the-limits)), counted by
`reason8 bot check --infolog` and summed over the teams:

| minutes | decisions | carried out | left to BARb | ended at once |
| ------- | --------: | ----------: | -----------: | ------------: |
| 0–4     |     5,533 |       83.8% |         9.4% |          6.8% |
| 4–8     |    23,209 |       51.3% |        30.9% |         17.8% |
| 8–12    |    39,169 |       45.8% |        37.5% |         16.8% |
| 12–16   |    39,644 |       44.1% |        36.9% |         18.9% |
| 16–20   |    30,854 |       43.5% |        38.2% |         18.2% |
| all     |   138,409 |       47.3% |        35.2% |         17.5% |

By kind of builder, over the 20 minutes:

| builder      | decisions | carried out | left to BARb | ended at once |
| ------------ | --------: | ----------: | -----------: | ------------: |
| commander    |     5,455 |       91.3% |         0.0% |          8.7% |
| construction |    24,855 |       79.4% |         0.0% |         20.6% |
| factory      |    12,450 |       99.3% |         0.0% |          0.7% |
| tower        |    40,867 |       29.8% |        61.8% |          8.4% |
| other        |    54,782 |       29.5% |        42.9% |         27.5% |

By kind of answer, the choices (a decision drawn again has several), those
that could not be given, ended at once and were carried out:

| answer          | chosen | not given | ended at once | carried out |
| --------------- | -----: | --------: | ------------: | ----------: |
| `assist`        | 26,596 |     5,982 |         3,362 |      17,248 |
| `reclaim`       | 28,119 |    13,517 |         7,258 |       7,344 |
| `repair`        | 29,017 |    18,990 |         2,740 |       7,270 |
| `resurrect`     | 16,519 |     3,690 |         6,874 |       5,955 |
| extractor       |  3,053 |       532 |           792 |       1,729 |
| factory         |    396 |         6 |           110 |         280 |
| other structure | 16,267 |        79 |         2,973 |      13,213 |
| unit            | 13,188 |       738 |            90 |      12,360 |

- **What does not turn into work is the jobs.** Of the 43,534 choices that
  could not be given, 42,179 were jobs with no target: `repair` (18,990),
  `reclaim` (13,517), `assist` (5,982) and `resurrect` (3,690). The rest were
  units not available (773), extractors with no free metal spot (532) and
  structures no BARb task builds (50).
- **Rezbots' reclaim and resurrect end at once.** 7,258 of 28,119 reclaims and
  6,874 of 16,519 resurrections ended within a second, as in the opening:
  BARb's reclaim task drops itself at the builder's first idle event, and why
  the rezbot is idle again so soon is still not known.
- **Construction units' orders end at once one time in five**: 2,973 of the
  16,267 other structures and 792 of the 3,053 extractors ended within a
  second. Why was not looked into.
- **Drawing again changes little in the totals.** In the 10.5-minute games
  with the limits off, decisions left to BARb went from 33.6% to 31.6% and
  carried out from 50.4% to 51.8%. The commander, construction units and
  factories were left to BARb in 4 to 9% of their decisions before and in none
  after; turrets went from 69.4% to 64.1% and rezbots from 46.7% to 48.3%:
  when every job of a turret has nothing to do, nothing is left to draw.
- **Assisting a build near the builder does not help.** A version whose
  `assist` first helped the structure under construction nearest to the
  builder, within 600, instead of BARb's choice (a factory that wants help,
  else guarding the closest one), built 83.6% (80.7–86.2%) of BARb's metal
  value at 10:00, against 83.3% (79.9–87.1%), in the same 10.5-minute games.
  In the two games of seed 1 the bot's construction units spent 46% of their
  build time helping others build, BARb's 30 to 36%, and a third of their
  build time went to units factories made, mostly more construction units and
  rezbots: what the model orders, not where `assist` goes. The version was not
  kept.
- In the games with the limits on (10.5 minutes, 20 games) the shares are
  those with the limits off: 52.5% carried out, 30.3% left to BARb, 17.1%
  ended at once.
- Every one of the 160 teams met the enemy before 20:00 and the model went on
  deciding; its orders ended at 20:00 for all of them. `reason8 bot check`
  passed for all 20 games: no script error, no command dropped.

#### Loading and deciding

| measure                                            |    `builder_v2` |    `builder_v1` |
| -------------------------------------------------- | --------------: | --------------: |
| file (MB)                                          |             221 |            73.5 |
| trees, nodes                                       | 48,900, 868,692 | 28,900, 489,020 |
| reading the file, in the game (s)                  |      6.4 to 8.1 |             2.8 |
| reading the file, `test_trees` (s)                 |             7.3 |             2.8 |
| the model's arrays (MB)                            |            28.5 |            13.7 |
| resident memory after reading, `test_trees` (MB)   |            59.5 |            24.7 |
| peak memory of `test_trees`, with the vectors (MB) |             296 |             146 |
| one decision, `test_trees` (ms)                    |             1.7 |             0.9 |
| peak memory of the 8v8 engine (MB)                 |           6,070 |           6,020 |

The first AI of the process reads the file while the game loads, the other
seven share it; reading it in the game is the time the library logs. A
decision walks all 48,900 trees: 1.7 ms, against 0.9 ms for `builder_v1`
measured the same way, both on a machine running two engines. In a 20-minute
8v8 game the eight Reason8 AIs make about 6,900 decisions, 12 s of evaluation
in all. The engine's peak memory is the mean over the 10.5-minute evaluation
games of each model with the limits off
([`evaluation.md`](#the-models-bot-with-and-without-the-limits)).

### The bot's own commands

**Summary.** Giving the builders' and factories' commands itself, instead of
handing the model's orders to BARb's managers, makes the orders turn into
work, but not the bot stronger: it builds as much as before, within the
intervals from 10:00 on. With the limits off it has built 97% of BARb's metal
value at 4:00 (93% before), 85% at 10:00 (83%), 65% at 15:00 (61%) and 37% at
20:00 (39%). At 15:00 it still has about half of BARb's extractors, 3.2
against 6.2, as before: the model orders few extractors after the opening, and
those it orders find a spot. The gap is in what the model orders, not in where
or on what; the positions that meet the enemy first still lose almost all they
built.

The bot whose library gives the commands
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md),
[`in-game.md`](../reference/in-game.md#when-the-model-decides)) against stock
BARb, 20.5-minute games, seeds 1 to 10, 160 pairs of teams, Supreme Isthmus,
the limits off; "before" is the same model with its orders given as BARb's
tasks ([above](#the-models-bot-with-and-without-the-limits); its 4:00 and
10:00 are from the 10.5-minute games, the new ones from the 20.5-minute
games):

| limits off    | 4:00, before | 4:00, now    | 10:00, before | 10:00, now    |
| ------------- | ------------ | ------------ | ------------- | ------------- |
| metal income  | 78% (71–85)  | 91% (87–96)  | 78% (74–83)   | 80% (76–85)   |
| energy income | 82% (79–87)  | 98% (93–103) | 74% (68–82)   | 105% (99–113) |
| built metal   | 93% (91–94)  | 97% (95–98)  | 83% (80–87)   | 85% (82–88)   |
| built energy  | 94% (92–96)  | 97% (95–99)  | 85% (81–90)   | 91% (87–94)   |
| units         | 79% (75–83)  | 87% (83–91)  | 86% (82–91)   | 95% (90–101)  |

| limits off    | 15:00, before | 15:00, now  | 20:00, before | 20:00, now  |
| ------------- | ------------- | ----------- | ------------- | ----------- |
| metal income  | 47% (43–52)   | 57% (54–61) | 26% (22–31)   | 28% (23–32) |
| energy income | 50% (46–55)   | 82% (75–90) | 30% (25–35)   | 38% (31–44) |
| built metal   | 61% (57–65)   | 65% (60–70) | 39% (34–43)   | 37% (31–42) |
| built energy  | 61% (57–65)   | 72% (66–79) | 35% (31–39)   | 38% (32–46) |
| units         | 65% (60–70)   | 89% (81–98) | 43% (38–49)   | 56% (46–68) |

Finished units per team, the bot's against BARb's in the same games, counted
from the state export; "before" counted the same way from the games above:

| at    | extractors, before | extractors, now | factories, now | turrets, now | rezbots, now |
| ----- | ------------------ | --------------- | -------------- | ------------ | ------------ |
| 4:00  | 3.3 (4.1)          | 3.9 (4.1)       | 1.0 (1.0)      | 0.4 (0.0)    | 1.5 (0.1)    |
| 10:00 | 4.2 (5.2)          | 4.3 (5.2)       | 1.0 (1.1)      | 3.9 (2.0)    | 3.2 (1.1)    |
| 15:00 | 3.2 (6.2)          | 3.2 (6.2)       | 0.8 (1.4)      | 5.4 (2.6)    | 2.9 (2.0)    |
| 20:00 | 2.1 (7.3)          | 1.9 (7.3)       | 0.5 (1.7)      | 4.3 (3.7)    | 1.5 (4.2)    |

Built metal at 20:00 by position: Armada P1 102%, P2 58%, P3 44%, P4 9%, P5
5%, P6 6%, P7 15%, P8 57%; Cortex P9 69%, P10 63%, P11 37%, P12 13%, P13 2%,
P14 10%, P15 24%, P16 77%.

- **Better only in the opening.** Built metal at 4:00 is 97% (95–98%) against
  93% (91–94%), and energy income and units are higher up to 15:00; built
  metal from 10:00 on is within the intervals of before.
- **The extractors are what the model orders.** Over the 160 teams the model
  ordered 897 extractors in the first 4 minutes, 438 from 4:00 to 10:00, 324
  from 10:00 to 15:00 and 244 after: about 6 per team after 4:00, while its
  teams have fewer at 20:00 than at 10:00 and BARb's two more. 124 extractor
  orders found no free metal spot the builder could reach safely, almost all
  after 10:00; the usual spots and the nearest free ones are not what is
  missing.
- **The front positions still collapse.** P4 to P7 and P12 to P15 end at 2 to
  24% of BARb's built metal, P1 and P16 at 102% and 77%. The model decides
  without seeing the enemy, and the bot builds more construction turrets and
  rezbots and fewer factories than BARb.
- `reason8 bot check` passed for all 20 games: no script error, no command
  dropped, every team's orders decided by the model to 20:00. An earlier build
  crashed the engine when a job's target was an aircraft outside the map; the
  games above are with the fix.

### The bot's own orders

**Summary.** With the library giving the commands, 92% of the orders it gives
are carried out and none of the model's decisions goes to BARb; past the
opening, 9 of 10 orders of commanders, construction units and factories are
carried out. Construction turrets and rezbots still have nothing to do most of
the time: 57% and 67% of their decisions end without an order, waiting 5 s,
because no job of theirs has a target within reach. A build that started
nothing was placed again 2,184 times, 179 orders were stopped as stuck, and
the library made no decision for BARb.

The 20 games of [The bot's own commands](#the-bots-own-commands), counted by
`reason8 bot check --infolog` (`own_orders`, `by_kind`) and summed over the
160 Reason8 teams:

| minutes |   given | carried out | refused |  waits | ended at once | placed again |
| ------- | ------: | ----------: | ------: | -----: | ------------: | -----------: |
| 0–4     |   6,307 |       6,182 |   1,709 |  2,248 |            82 |          132 |
| 4–8     |  17,688 |      16,609 |   8,195 | 12,532 |         1,032 |          343 |
| 8–12    |  28,918 |      26,512 |  13,225 | 20,720 |         2,308 |          518 |
| 12–16   |  32,675 |      29,692 |  12,790 | 19,127 |         2,967 |          642 |
| 16–20   |  26,625 |      24,020 |  10,522 | 15,399 |         2,575 |          518 |
| all     | 114,879 |     105,397 |  47,549 | 71,757 |         9,230 |        2,184 |

"Refused" are choices that could not be given (no place or target), each drawn
again; "all" includes the last half minute. By kind of builder:

| builder      | decisions | carried out | ended at once | without order |
| ------------ | --------: | ----------: | ------------: | ------------: |
| commander    |     7,136 |       96.6% |          3.4% |          0.0% |
| construction |    46,335 |       87.5% |         12.4% |          0.0% |
| factory      |    17,243 |       99.9% |          0.0% |          0.0% |
| tower        |    54,438 |       39.8% |          3.5% |         56.5% |
| other        |    61,484 |       31.0% |          2.2% |         66.7% |

How the 113,365 orders with commands ended: done 97,804, guards timed out
after a minute 7,849, nothing started 5,555 (after being placed again), the
builder destroyed 1,655, unfinished 323, stuck 179.

- **What BARb did with the turrets' and rezbots' decisions is now waiting.**
  Before, 62% of the turrets' and 43% of the rezbots' decisions fell to BARb
  ([The whole-game model's orders](#the-whole-game-models-orders)); now 57%
  and 67% end without an order. Their carried-out share rose from 30% to 40%
  and from 30% to 31%.
- **Jobs on the nearest target turn into work.** Ended at once fell from 17.5%
  of the decisions to 4.9%: an idle event within half a second of the commands
  was then taken for a late one, and a target is chosen among those that
  exist.
- **Construction units' builds still end at once one time in eight**, mostly
  extractors and structures whose site the engine refused, which are then
  placed again.

## Cost

The table took 10 minutes to build with 32 threads within a 24 GB memory limit
(the split files written with 4 threads), and is 916 MB. Writing the steps for
training takes one to two minutes, 50 games at a time. `builder_v2` trained in
45 minutes on the GPU (`builder_v2_no_skill` in 44) within a 40 GB memory
limit; checking and writing each file took about 5 minutes more. Scoring three
models on the test split took 6 minutes within 24 GB.
