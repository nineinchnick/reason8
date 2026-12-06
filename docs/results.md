# Results: scores for predicting the next order

These scores measure how well each model predicts players' next orders on test
games held out from training. The models include rules based on counts, the
retired builders' trees and the current network for builders' and factories'
orders (the policy). All use the protocol of
[ADR 0016](decisions/0016-evaluate-on-held-out-games.md): games split by
match, one step per decision (a drag or a quick run of clicks on one unit is
one step), top-1, top-3 and log-loss in nats, 95% intervals from resampling
whole games. Models are compared and chosen on validation; the test split is
scored once per reported model.
[Machine-learning terms](reference/architecture.md#the-terms).

Scores are comparable only within one table below: each predicts a different
answer on different steps. Better scores here do not make a better player: the
bot is judged in the game
([ADR 0003](decisions/0003-set-the-goal-and-judge-it-in-the-game.md),
[`evaluation.md`](reference/evaluation.md)).

## Summary

Over the first 20 minutes of the game, the trees (`builder_v2`, which the bot
no longer plays) get 61.8% of players' next orders right, against 50.9% for
the trigram told the faction; the neural policy gets 62.7%, a little more.
Over whole games the policy the bot plays (`neural_policy_v2_no_strategy`)
gets 67.1%, the trees 65.2%. On the openings alone, counting sets a high bar:
the best n-gram gets 48.1% of the next build orders right, and repeating the
previous step 32.3%.

| table                                  | model                                        | top-1 |
| -------------------------------------- | -------------------------------------------- | ----- |
| whole game (`context_v3`)              | trigram, faction                             | 50.9% |
| whole game (`context_v3`)              | trees `builder_v2`                           | 61.8% |
| whole game (`context_v3`)              | neural policy `neural_policy_v1`             | 62.7% |
| whole game, all minutes (`policy_v2`)  | trees `builder_v2`                           | 65.2% |
| whole game, all minutes (`policy_v2`)  | neural policy `neural_policy_v2_no_strategy` | 67.1% |
| openings, builders (`context_v2`)      | 4-gram, faction, map and position            | 52.8% |
| openings, builders (`context_v2`)      | trees `builder_v1`                           | 62.2% |
| openings, build orders (`openings_v2`) | 4-gram, faction, map and position            | 48.1% |

## The whole game (`context_v3`)

Measured on
: The decision table `context_v3`
  ([`context-dataset.md`](reference/context-dataset.md)): every build order
  and job players gave their builders in the first 20 minutes of the
  re-simulated games. Test split: 285 games, 773,483 steps, every step scored,
  one row per step (the order view), with the mask of the answers the builder
  can never give
  ([ADR 0007](decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)).
  The n-grams are trained on the steps of the table's training games.

```sh
# the trees and the n-grams were scored with `reason8 model score`, removed
# with the trees; the policies on their samples, policy_samples_v1, which are
# no longer kept: the command now reads the current samples
uv run reason8 policy score data/models/neural_policy_v1*.pt --split test
```

| model                                        | top-1             | log-loss            |
| -------------------------------------------- | ----------------- | ------------------- |
| repeat the previous step                     | 47.2% (46.8–47.5) | 2.142 (2.128–2.155) |
| trigram, faction                             | 50.9% (50.6–51.4) | 1.721 (1.707–1.734) |
| 4-gram, faction, map and position            | 50.8% (50.4–51.2) | 1.888 (1.870–1.906) |
| trees `builder_v1` (trained on openings)     | 56.9% (56.6–57.3) | 1.488 (1.473–1.502) |
| trees `builder_v2`                           | 61.8% (61.4–62.2) | 1.196 (1.185–1.207) |
| trees `builder_v2_no_skill`                  | 61.8% (61.4–62.2) | 1.198 (1.187–1.209) |
| neural policy `neural_policy_v1`             | 62.7% (62.3–63.0) | 1.141 (1.130–1.152) |
| neural policy `neural_policy_v1_no_strategy` | 62.6% (62.2–62.9) | 1.145 (1.134–1.156) |
| neural policy `neural_policy_v1_no_entities` | 61.5% (61.1–61.8) | 1.203 (1.193–1.213) |

`builder_v2` is the trees the bot played before the policy;
`neural_policy_v1_no_strategy` is the first policy the bot played, and its
successor on whole games is below. Top-3, the orders players clicked, game
minutes and kinds of builder for the trees:
[`whole-game-model.md`](research/whole-game-model.md); for the policy, and its
targets, places and stop answer:
[`neural-policy.md`](research/neural-policy.md).

## The whole game, all minutes (`policy_v2`)

Measured on
: The policy table `policy_v2`
  ([`context-dataset.md`](reference/context-dataset.md#the-policy-table-policy_v2)):
  the orders of whole games in state format 8, not only their first 20
  minutes. Test split: the same 285 games, 1,107,569 steps.

```sh
uv run reason8 policy score data/models/neural_policy_v2_no_strategy*.pt --split test
```

| model                                              | top-1             | log-loss            |
| -------------------------------------------------- | ----------------- | ------------------- |
| trees `builder_v2`                                 | 65.2% (64.6–65.9) |                     |
| neural policy `neural_policy_v2_no_strategy`       | 67.1% (66.4–67.8) | 1.022 (1.002–1.040) |
| neural policy `neural_policy_v2_no_strategy_seed0` | 67.2% (66.5–67.9) | 1.019 (0.999–1.038) |
| neural policy `neural_policy_v2_no_strategy_seed2` | 67.1% (66.5–67.9) | 1.019 (0.999–1.037) |

The three policies are trainings of one recipe from seeds 1, 0 and 2. They
score alike here and play differently. The default build uses seed 1,
`neural_policy_v2_no_strategy`. In its latest 20 games it had 87% of BARb's
built metal at 10:00 and 37% at 20:00.
[Comparison between trainings](research/policy-on-whole-games.md) and
[latest games](reference/evaluation.md#the-shipped-policy-against-barb).

## The openings, with builders and jobs (`context_v2`)

Measured on
: The decision table of the openings `context_v2`: the build orders and jobs
  of the openings of 2,996 re-simulated games of a sample of the slice. Test
  split: 286 games, 129,525 steps, the first 30 steps of each opening, with
  the mask of the answers the builder can never give. The n-grams are trained
  on the table's training games.

What each group of the game state adds, with trees trained for up to 400
rounds on the view with one row per builder an order went to (scores in the
order view are within 0.2 points):

| model                                | top-1             | top-3             | log-loss            |
| ------------------------------------ | ----------------- | ----------------- | ------------------- |
| trees: order history                 | 56.0% (55.6–56.4) | 85.5% (85.2–85.9) | 1.260 (1.247–1.272) |
| trees: order history and the builder | 60.5% (60.1–60.9) | 88.2% (87.9–88.5) | 1.131 (1.118–1.145) |
| trees: the inputs of ADR 0007        | 63.8% (63.3–64.2) | 89.9% (89.6–90.1) | 1.039 (1.026–1.053) |

The model files of the openings, 100 rounds, scored from the files in the
order view:

| model                             | top-1             | top-3             | log-loss            | top-1, clicked    |
| --------------------------------- | ----------------- | ----------------- | ------------------- | ----------------- |
| repeat the previous step          | 39.7% (39.3–40.1) | 66.5% (66.1–66.8) | 2.165 (2.150–2.180) | 40.1% (39.6–40.6) |
| trigram, faction                  | 50.3% (49.9–50.6) | 79.6% (79.3–79.9) | 1.518 (1.508–1.529) | 46.8% (46.3–47.2) |
| 4-gram, faction, map and position | 52.8% (52.4–53.2) | 81.8% (81.4–82.1) | 1.527 (1.510–1.544) | 47.0% (46.5–47.5) |
| trees `builder_v1`                | 62.2% (61.8–62.6) | 89.2% (88.9–89.4) | 1.075 (1.063–1.089) | 55.2% (54.5–55.8) |
| trees `builder_v1_no_skill`       | 62.1% (61.7–62.5) | 89.0% (88.8–89.3) | 1.081 (1.068–1.095) | 55.1% (54.4–55.6) |

```sh
uv run reason8 context measure --split test
# the trees builder_v1 were scored with `reason8 model score`, removed with them
```

The groups one by one, the kinds of builder, skill and the size of the file:
[`context.md`](research/context.md).

## The openings, build orders only (`openings_v2`)

Measured on
: The opening dataset `openings_v2` as built on 2026-11-24 from the 42,904
  parsed replays of the slice
  ([`openings-dataset.md`](reference/openings-dataset.md)): players' build
  orders up to their first contact with the enemy, with the unit as the
  answer. Trained on 33,657 games (536,288 openings); test split: 4,270 games,
  68,067 openings, the first 30 steps of each, 1,795,375 steps. These are the
  counting baselines, which know only the steps before and what is known
  before the game: the player's faction, the map and the start position.

```sh
uv run reason8 baseline                 # validation: compare and choose
uv run reason8 baseline --split test    # the tables below, and by position
```

### The models

uniform
: Every unit equally likely. Its top-1 is 0%, because the true unit ties with
  all others and ties count against the model.

unit frequency, unit frequency per faction
: The most ordered units, overall or of the player's faction, whatever came
  before.

repeat the previous step
: The unit of the previous step, with the share of steps that repeat the one
  before them in training; the rest by the faction's frequencies.

bigram, trigram, 4-gram, faction
: The next unit after the previous one, two or three steps of the same
  faction. The start of the opening counts as a step, so the first steps are
  predicted from what players of the faction do first.

trigram, faction and map; and role; and position
: The faction trigram, told the map, the map and the role of the start
  position, or the map and the position itself: each history length is tried
  with that condition first and then without it.

4-gram, faction, map and position
: The same with three previous steps.

The n-grams interpolate from the most specific context down to plain unit
frequencies and then to the uniform distribution, with Witten-Bell weights: a
context is trusted as much as it has seen different next units. Each model is
counted on every step of the training openings and scored on the first 30
steps of each held-out opening.

### Validation

| model                              | top-1             | top-3             | log-loss            |
| ---------------------------------- | ----------------- | ----------------- | ------------------- |
| uniform                            | 0.0% (0.0–0.0)    | 0.0% (0.0–0.0)    | 6.219 (6.219–6.219) |
| unit frequency                     | 10.8% (10.7–11.0) | 30.9% (30.7–31.1) | 3.839 (3.829–3.848) |
| unit frequency per faction         | 19.8% (19.6–19.9) | 43.0% (42.8–43.1) | 3.118 (3.112–3.125) |
| repeat the previous step           | 32.1% (32.0–32.2) | 51.9% (51.8–52.1) | 2.871 (2.864–2.877) |
| bigram, faction                    | 39.5% (39.4–39.6) | 65.6% (65.4–65.7) | 2.125 (2.120–2.130) |
| trigram, faction                   | 43.2% (43.1–43.3) | 70.3% (70.2–70.4) | 1.953 (1.948–1.957) |
| 4-gram, faction                    | 45.3% (45.2–45.4) | 72.3% (72.2–72.4) | 1.876 (1.872–1.881) |
| trigram, faction and map           | 44.6% (44.5–44.7) | 71.3% (71.2–71.4) | 1.905 (1.900–1.909) |
| trigram, faction, map and role     | 45.5% (45.4–45.6) | 72.8% (72.7–72.9) | 1.812 (1.808–1.817) |
| trigram, faction, map and position | 46.1% (46.0–46.3) | 73.5% (73.4–73.6) | 1.793 (1.789–1.798) |
| 4-gram, faction, map and position  | 48.0% (47.9–48.1) | 74.8% (74.7–74.9) | 1.781 (1.776–1.786) |

The lowest log-loss is `4-gram, faction, map and position` (1.781), which is
the model the detailed tables are about and the one that is saved.

### Test

| model                              | top-1             | top-3             | log-loss            |
| ---------------------------------- | ----------------- | ----------------- | ------------------- |
| uniform                            | 0.0% (0.0–0.0)    | 0.0% (0.0–0.0)    | 6.219 (6.219–6.219) |
| unit frequency                     | 10.7% (10.6–10.9) | 30.9% (30.8–31.1) | 3.835 (3.824–3.844) |
| unit frequency per faction         | 19.8% (19.7–19.9) | 43.0% (42.8–43.2) | 3.113 (3.107–3.119) |
| repeat the previous step           | 32.3% (32.1–32.4) | 52.0% (51.9–52.2) | 2.864 (2.857–2.870) |
| bigram, faction                    | 39.6% (39.5–39.7) | 65.6% (65.5–65.8) | 2.122 (2.117–2.126) |
| trigram, faction                   | 43.3% (43.2–43.4) | 70.4% (70.3–70.5) | 1.947 (1.942–1.952) |
| 4-gram, faction                    | 45.4% (45.3–45.5) | 72.4% (72.3–72.6) | 1.870 (1.865–1.875) |
| trigram, faction and map           | 44.7% (44.6–44.8) | 71.4% (71.3–71.5) | 1.898 (1.893–1.902) |
| trigram, faction, map and role     | 45.7% (45.6–45.8) | 72.9% (72.8–73.0) | 1.806 (1.802–1.811) |
| trigram, faction, map and position | 46.3% (46.2–46.4) | 73.5% (73.5–73.6) | 1.788 (1.784–1.792) |
| 4-gram, faction, map and position  | 48.1% (48.0–48.2) | 74.9% (74.8–75.0) | 1.773 (1.768–1.778) |

1795375 steps scored per model. Chosen on validation log-loss:
`4-gram, faction, map and position`.

`trigram, faction` on raw orders (no orders merged), for comparison with the
measurements in [`game-versions.md`](research/game-versions.md) and
[`maps/`](research/maps/README.md): 60.4% (60.3–60.5), 81.4% (81.4–81.5),
1.458 (1.455–1.462) over 1983212 orders.

The tables below are for `4-gram, faction, map and position`. The last column
is its top-1 minus that of `trigram, faction` on the same steps, in points,
with a paired interval.

#### By step of the opening

| step  | games | steps  | top-1             | top-3             | log-loss            | top-1 vs reference     |
| ----- | ----- | ------ | ----------------- | ----------------- | ------------------- | ---------------------- |
| 1     | 4270  | 68067  | 96.7% (96.5–96.8) | 99.5% (99.4–99.5) | 0.152 (0.146–0.159) | +5.7 (+5.6 to +5.9)    |
| 2–5   | 4270  | 272218 | 49.8% (49.6–50.1) | 83.6% (83.4–83.7) | 1.421 (1.415–1.427) | +15.2 (+14.9 to +15.4) |
| 6–10  | 4270  | 339365 | 43.9% (43.7–44.1) | 74.5% (74.3–74.7) | 1.784 (1.777–1.790) | +4.3 (+4.2 to +4.5)    |
| 11–20 | 4270  | 636684 | 45.0% (44.9–45.2) | 71.9% (71.8–72.1) | 1.914 (1.907–1.922) | +2.7 (+2.6 to +2.8)    |
| 21–30 | 4270  | 479041 | 47.4% (47.2–47.6) | 70.9% (70.7–71.0) | 2.008 (1.999–2.017) | +2.0 (+1.9 to +2.1)    |

#### By map

| map                      | games | steps  | top-1             | top-3             | log-loss            | top-1 vs reference  |
| ------------------------ | ----- | ------ | ----------------- | ----------------- | ------------------- | ------------------- |
| All That Glitters v2.2.3 | 1961  | 873804 | 49.3% (49.2–49.5) | 76.3% (76.1–76.4) | 1.699 (1.694–1.705) | +4.7 (+4.6 to +4.8) |
| Rosetta 1.4.4            | 128   | 50284  | 47.8% (47.3–48.3) | 76.4% (75.9–76.8) | 1.760 (1.734–1.789) | +9.0 (+8.5 to +9.4) |
| Supreme Isthmus v2.1     | 2181  | 871287 | 46.9% (46.8–47.1) | 73.5% (73.4–73.7) | 1.847 (1.840–1.854) | +4.8 (+4.7 to +4.9) |

#### By faction

| faction | games | steps  | top-1             | top-3             | log-loss            | top-1 vs reference  |
| ------- | ----- | ------ | ----------------- | ----------------- | ------------------- | ------------------- |
| Armada  | 4270  | 965788 | 48.7% (48.6–48.8) | 75.9% (75.8–76.0) | 1.732 (1.727–1.738) | +5.0 (+4.9 to +5.1) |
| Cortex  | 4270  | 787362 | 47.6% (47.4–47.8) | 74.0% (73.9–74.2) | 1.803 (1.796–1.810) | +4.8 (+4.7 to +5.0) |
| Legion  | 435   | 42225  | 44.7% (44.1–45.4) | 70.2% (69.6–70.9) | 2.143 (2.103–2.186) | +2.4 (+2.0 to +2.9) |

#### By era

| era                                 | games | steps  | top-1             | top-3             | log-loss            | top-1 vs reference  |
| ----------------------------------- | ----- | ------ | ----------------- | ----------------- | ------------------- | ------------------- |
| Air constructors and mobile jammers | 1306  | 552290 | 48.4% (48.2–48.6) | 75.3% (75.1–75.5) | 1.756 (1.748–1.764) | +5.0 (+4.8 to +5.1) |
| August balance patch                | 568   | 242023 | 48.5% (48.3–48.8) | 75.3% (75.0–75.6) | 1.754 (1.740–1.768) | +5.0 (+4.8 to +5.2) |
| July balance patch                  | 771   | 323496 | 48.2% (47.9–48.4) | 75.0% (74.8–75.3) | 1.767 (1.756–1.778) | +5.0 (+4.9 to +5.2) |
| May balance patch                   | 1426  | 595126 | 47.7% (47.5–47.9) | 74.5% (74.3–74.6) | 1.794 (1.785–1.804) | +4.6 (+4.5 to +4.8) |
| Season 3                            | 199   | 82440  | 47.4% (46.9–47.9) | 74.2% (73.7–74.7) | 1.813 (1.789–1.836) | +4.4 (+4.0 to +4.7) |

Per map and start position, `reason8 baseline --split test` prints the same
columns; the findings below quote them.

### Until first contact, against the first 8 minutes

The same replays built both ways (`--cutoff window` builds the 8-minute
openings), the same games in every split, `4-gram, faction, map and position`,
which validation chooses in both, on test:

| trained on          | scored on           | openings | steps   | top-1             | top-3             | log-loss            |
| ------------------- | ------------------- | -------- | ------- | ----------------- | ----------------- | ------------------- |
| the first 8 minutes | the first 8 minutes | 67902    | 2000040 | 46.4% (46.3–46.5) | 72.6% (72.5–72.7) | 1.866 (1.861–1.872) |
| the first 8 minutes | until first contact | 68067    | 1795375 | 48.0% (47.9–48.1) | 74.7% (74.6–74.8) | 1.768 (1.764–1.773) |
| until first contact | until first contact | 68067    | 1795375 | 48.1% (48.0–48.2) | 74.9% (74.8–75.0) | 1.773 (1.768–1.778) |

The middle row is `reason8 baseline --split test --train-dataset` with the
8-minute build. On validation the first and the last row are 46.3%, 72.4% and
1.875 against 48.0%, 74.8% and 1.781.

### Findings

- **Counting sets a high bar.** The chosen n-gram predicts the next step right
  48.1% of the time and has it among its three guesses 74.9% of the time, on
  test. Repeating the previous step already gives 32.3% top-1: openings are
  runs of extractors and energy. Unit frequencies alone reach 19.8%.
- **Merging quick runs of clicks lowers the scores of the history models.** A
  run of clicks on one unit within 0.2 s used to be several steps, the later
  ones nearly free to predict. Merged into one step, as drags are
  ([ADR 0016](decisions/0016-evaluate-on-held-out-games.md)), they take 13% of
  the steps away, and the models that predict repeats lose the most: the
  repeat baseline 8 points of top-1, the n-grams 3 to 5.
- **Steps before first contact are easier to predict.** Scored on the openings
  that end at first contact, the model trained on 8-minute openings gets 48.0%
  of the steps right instead of 46.4%, and 1.768 instead of 1.866 nats: the
  steps left out were predicted worse than the rest. Trained on the cut
  openings instead, it gains 0.1 points of top-1 and loses 0.005 nats, with
  two thirds of the training orders: no better. The change shows at steps 21
  to 30, which only openings with a late contact reach: 47.4% top-1 and 70.9%
  top-3 there, against 43.6% and 66.4% in the 8-minute openings.
- **Fewer steps are scored.** 1,795,375 instead of 2,000,040: an opening that
  ends before its 30th step is scored whole, and 56% of the openings reach 30
  steps, against 90% of the 8-minute ones.
- **Short histories carry most of it.** Going from one previous step to two
  gains 3.7 points of top-1, from two to three 2.1. With the map and position,
  the third step gains another 1.8 points.
- **The map and the position help.** Telling the trigram the map and the role
  gains 2.4 points of top-1 and 0.14 nats of log-loss over the faction
  trigram; the exact position instead of the role adds 0.6 points and 0.02
  nats. The chosen model gains 4.8 points over the faction trigram on Supreme
  Isthmus and 9.0 on Rosetta, and up to 11.8 at a single position (Rosetta
  `P10`). It gains least at the Isthmus shipyard positions (`P8`, `P16`, 2.4
  points), whose openings vary the most.
- **The gain is at the start.** The chosen model gains 15.2 points at steps 2
  to 5, where the first factory and the first energy are chosen, and 2 to 3
  points after step 10. The first step is right 97% of the time, 5.7 points
  more than without the position.
- **No era stands out.** Top-1 is 47.4 to 48.5% in every opening era, as ADR
  0009 expected.
- **Raw orders flatter.** On raw orders, where a drag counts each building and
  a run of clicks each click, the faction trigram scores 60.4% top-1, the
  number the earlier measurements in [`maps/`](research/maps/README.md)
  report. On steps it scores 43.3%.
- **Against StarCraft.** Justesen and Risi (2017) report a top-1 error of
  54.6% and a top-3 error of 22.9% predicting the next build in StarCraft from
  replays. Here the errors are 51.9% and 25.1%: about the same, on a different
  game and a simpler model.

### The saved model

`reason8 baseline` saves the n-gram with the lowest validation log-loss to
`data/models/ngram_v2.json`: its levels, vocabulary and counts, what it was
trained on (`TrainedOn`: the first and last build and every unit it can order)
and the dataset's manifest. `load_model()` reads it back and `check_model()`
runs `check_game_version()`
([ADR 0009](decisions/0009-choose-the-games-to-learn-from.md)): it warns when
the game is a month or an opening-changing patch ahead of the training data
and refuses when the model can order a unit the game does not have.
`reason8 context measure` compares the trees of the decision table of the
openings with it.
