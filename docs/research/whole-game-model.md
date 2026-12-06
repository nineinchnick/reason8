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
sample (state format 7). The opening dataset still gives the players, their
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

The whole-game model scored better on held-out replays and built less in
games. The gap grew after first contact. The study helped establish that a
higher replay score needs a separate game comparison.

### The whole-game model's orders

In 20 games of `builder_v2` with the limits off and BARb's managers carrying
out the choices, 84% of model decisions led to work in the first four minutes
and 44–51% after that. After minute four, 31–38% fell back to BARb and 17–19%
ended promptly. Turrets and resurrection bots made 69% of decisions. They
often got jobs with no target, and 62% of turret and 43% of resurrection bot
decisions fell back to BARb. This evidence informed the move to direct
commands in
[ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md).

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

With direct commands, 92% of the orders sent were carried out. Decisions that
ended immediately fell from 17.5% to 4.9%, after choosing targets from units
that existed and handling a late idle event as such. Builders' work matched
the model's choices more often. From 10:00 onward, the measured built-metal
differences were within uncertainty.

## Cost

The table took 10 minutes to build with 32 threads within a 24 GB memory limit
(the split files written with 4 threads), and is 916 MB. Writing the steps for
training takes one to two minutes, 50 games at a time. `builder_v2` trained in
45 minutes on the GPU (`builder_v2_no_skill` in 44) within a 40 GB memory
limit; checking and writing each file took about 5 minutes more. Scoring three
models on the test split took 6 minutes within 24 GB.
