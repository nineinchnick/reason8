# Results: scores for predicting the next order

These scores measure how well the shipped neural policy predicts players' next
orders on games held out from training. They use the protocol of
[ADR 0016](decisions/0016-evaluate-on-held-out-games.md): games split by
match, one step per decision (a drag or a quick run of clicks on one unit is
one step), top-1 accuracy and log-loss in nats, with 95% intervals from
resampling whole games. Models are compared on validation; the test split is
scored once per reported model.
[Machine-learning terms](reference/architecture.md#the-terms).

Better replay scores do not guarantee a stronger bot: the bot is judged in
games against stock BARb
([ADR 0003](decisions/0003-set-the-goal-and-judge-it-in-the-game.md),
[`docs/README.md`](README.md),
[`evaluation.md`](reference/evaluation.md#the-shipped-policy-against-barb)).

## The shipped policy (`policy_v2`, whole games)

Measured on
: The policy table `policy_v2`
  ([`context-dataset.md`](reference/context-dataset.md#the-policy-table-policy_v2)):
  the orders of whole games in state format 8. Test split: 285 games,
  1,107,569 steps.

```sh
uv run reason8 policy score data/models/neural_policy_v2_no_strategy*.pt \
    data/models/neural_policy_v4_attention_seed1.pt --split test
```

| model                                              | top-1             | log-loss            |
| -------------------------------------------------- | ----------------- | ------------------- |
| neural policy `neural_policy_v4_attention_seed1`   | 68.8% (68.2–69.5) | 0.965 (0.945–0.983) |
| neural policy `neural_policy_v2_no_strategy`       | 67.1% (66.4–67.8) | 1.022 (1.002–1.040) |
| neural policy `neural_policy_v2_no_strategy_seed0` | 67.2% (66.5–67.9) | 1.019 (0.999–1.038) |
| neural policy `neural_policy_v2_no_strategy_seed2` | 67.1% (66.5–67.9) | 1.019 (0.999–1.037) |

The default build uses `neural_policy_v4_attention_seed1`, whose entities
nearest to the builder attend to each other: +1.8 points over
`neural_policy_v2_no_strategy` (paired interval +1.5 to +2.0). It is one
training. The other three policies are trainings of one recipe without
attention from seeds 1, 0 and 2. They score nearly identically on held-out
replays yet play very differently in games (ranging from 38% to 88% of BARb's
built metal at 20:00 with limits off). See
[`docs/README.md`](README.md#how-it-compares-to-barb-right-now) and
[`evaluation.md`](reference/evaluation.md#the-shipped-policy-against-barb) for
its current in-game standing (95% of BARb's built metal at 10:00 and 50% at
20:00 under the default options), and
[`policy-on-whole-games.md`](research/policy-on-whole-games.md) for the
between-seed comparison.

## Earlier baselines and studies

Earlier model generations and opening-only benchmarks live with their studies
so this page stays focused on what the bot currently plays:

- [Opening counting baselines (`openings_v2`)](research/openings-baselines.md):
  n-gram floor on openings before any game state (48.1% top-1, 74.9% top-3).
- [Opening decision-table trees](research/context.md#scores-from-the-saved-trees).
- [Whole-game trees](research/whole-game-model.md#scores).
- [First neural policy](research/neural-policy.md#the-answer).
