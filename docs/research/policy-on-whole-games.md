# The policy trained on whole games of state format 8

## Summary

**The policy trained on the 2,402 training games as whole games of state
format 8 plays better than the first policy on Supreme Isthmus and no worse on
two other maps, but only two of its three trainings do: the same recipe from
another seed plays worse.** The three trainings score the same on held-out
replays (67.1% to 67.2% of players' next orders) and built ×0.92, ×1.03 and
×1.07 of the first policy's metal at 10:00 on Supreme Isthmus. On game seeds
neither was chosen on, the training of seed 1 built ×1.09 at 10:00 there
(×1.03 to ×1.15), ×1.20 at 15:00 and ×1.36 at 20:00, and ×1.04 and ×1.01 on
All That Glitters and Rosetta, both within chance; pooled over the three maps
×1.05 (×1.01 to ×1.09). The training of seed 2 was as good on Supreme Isthmus
(×1.10) and no better elsewhere (×0.96 and ×1.01). Seed 1,
`neural_policy_v2_no_strategy`, is the policy the bot played until the one
with attention between entities replaced it
([`neural-policy.md`](neural-policy.md#attention-between-nearby-entities)).
[Machine-learning terms](../reference/architecture.md#the-terms).

More games still help the score on replays, slowly: 63.6%, 65.8% and 67.2%
from a quarter, a half and all of the training games, so another doubling is
worth about a point. The score on replays did not tell the three trainings
apart, and one head's score moved by 20 points between them without a trace in
play.

What can be used:

- `data/models/neural_policy_v2_no_strategy.pt` and its `.r8policy` file, the
  training of seed 1; next to it `_seed0` and `_seed2`, the two others.
- The rule that a candidate model is trained at least twice and the best
  training confirmed on fresh game seeds
  ([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).
- The weak spot to look at next: on All That Glitters both good trainings have
  a smaller army at 10:00 than the first policy (seed 1: ×0.73, ×0.58 to
  ×0.92), and all three build less wind, energy storage, defences and fighter
  aircraft by 10:00 than it did.

## What was trained

The network of [`neural-policy.md`](neural-policy.md) without the strategy
summary, 553,627 weights, 10 epochs on the samples of the policy table
`policy_v2`: whole games in state format 8, 2,402 training games, 9.6 million
steps ([`tables-of-format-8.md`](tables-of-format-8.md)). A training takes 58
minutes on the RTX 4090. The three trainings differ only in `--seed` (0, 1 and
2), which sets the first weights and the order of the samples.

```sh
uv run reason8 policy train --epochs 10 --no-strategy --seed 1 \
    --name neural_policy_v2_no_strategy
uv run reason8 policy score data/models/neural_policy_v2_no_strategy*.pt --split test
```

The policy before it, `neural_policy_v1_no_strategy`, was trained on the first
20 minutes of the games in state format 7, 6.4 million steps.

## On held-out replays

The 285 test games, whole games, 1,107,569 steps; intervals from resampling
games.

| measure                         | seed 0 | seed 1 | seed 2 |
| ------------------------------- | ------ | ------ | ------ |
| answer, top-1                   | 67.2%  | 67.1%  | 67.1%  |
| answer, top-3                   | 87.6%  | 87.6%  | 87.7%  |
| answer, log-loss (nats)         | 1.019  | 1.022  | 1.019  |
| the trees `builder_v2`, top-1   | 65.2%  | 65.2%  | 65.2%  |
| second-tier factory, top-3      | 50.4%  | 47.8%  | 48.2%  |
| target of a reclaim (a feature) | 21.5%  | 39.8%  | 43.3%  |

The interval of the answer's top-1 is ±0.7 points; the trainings differ by 0.1
(paired interval −0.2 to 0.0 for seed 1 against seed 0).

The target of a reclaim is the one measure that moves. It is decided in the
later orders of a batch, where one training learned to point at the feature
the previous order already took. The bot gives one order per decision in the
games below, so it never reaches that case.

**More games.** Trained on a quarter (600), a half (1,201) and all (2,402) of
the training games and scored on the same test games, the answer's top-1 is
63.6%, 65.8% and 67.2%, and its log-loss 1.137, 1.063 and 1.019. On the 202
test games shared with the 2,097 games re-simulated first, the last 889 games
added 0.8 points (66.3% to 67.1%) and 6 points to the top-3 of the second-tier
factory (43.6% to 49.7%).

## In the game

Each run is 20 games of 20.5 minutes against stock BARb, 8 against 8: 10 seeds
from both sides, the human-like limits off, one order per decision
(`batch_cap=1`), the runs of a batch played interleaved. The measure is the
metal value the bot's teams have built as a share of BARb's in the same game,
and a run is compared with the run of the first policy in its batch
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

```sh
uv run reason8 bot build --policy neural_policy_v2_no_strategy ...
uv run reason8 eval games --data-dir data/bar --game "<game version>" \
    --engine-dir "<engine copy for this policy>" --seeds 10 --minutes 20.5 \
    --ai-option reaction_delays=off --ai-option command_budget=off \
    --ai-option batch_cap=1 --out data/runs/<run>
uv run reason8 eval fights data/runs/<first policy> data/runs/<run>
```

**The first batch**, Supreme Isthmus, seeds 1 to 10. Built metal as a share of
BARb's:

| policy       | 10:00 | 15:00 | 20:00 | against the first policy at 10:00 |
| ------------ | ----- | ----- | ----- | --------------------------------- |
| first policy | 100%  | 88%   | 62%   |                                   |
| seed 0       | 92%   | 72%   | 38%   | ×0.92 (×0.85 to ×0.99)            |
| seed 1       | 104%  | 98%   | 88%   | ×1.03 (×0.97 to ×1.09)            |
| seed 2       | 107%  | 98%   | 78%   | ×1.07 (×1.00 to ×1.13)            |

Seed 0 is worse than the first policy at every minute from 10:00 (×0.61 at
20:00, ×0.44 to ×0.84). Seeds 1 and 2 have more metal income at 20:00 than the
first policy (32 and 26 a second per team against 18), and seed 1 has more
second-tier builders at 15:00 (6.2 per side against 3.0).

**The confirmation.** Seed 2 led the first batch, so seeds 1 and 2 were played
again where neither had been chosen: Supreme Isthmus on seeds 11 to 20, and
All That Glitters and Rosetta on seeds 1 to 5 (10 games a run). Against the
first policy in the same batch:

| seed 1            | 10:00                  | 15:00                  | 20:00                  |
| ----------------- | ---------------------- | ---------------------- | ---------------------- |
| Supreme Isthmus   | ×1.09 (×1.03 to ×1.15) | ×1.20 (×1.07 to ×1.35) | ×1.36 (×1.08 to ×1.71) |
| All That Glitters | ×1.04 (×0.96 to ×1.12) | ×1.07 (×0.85 to ×1.33) | ×1.03 (×0.54 to ×1.95) |
| Rosetta           | ×1.01 (×0.94 to ×1.08) | ×0.97 (×0.84 to ×1.11) | ×0.85 (×0.55 to ×1.33) |
| pooled            | ×1.05 (×1.01 to ×1.09) | ×1.09 (×1.01 to ×1.18) | ×1.21 (×1.00 to ×1.45) |

| seed 2            | 10:00                  | 15:00                  | 20:00                  |
| ----------------- | ---------------------- | ---------------------- | ---------------------- |
| Supreme Isthmus   | ×1.10 (×1.03 to ×1.16) | ×1.16 (×1.01 to ×1.35) | ×1.24 (×0.93 to ×1.66) |
| All That Glitters | ×0.96 (×0.88 to ×1.04) | ×0.89 (×0.72 to ×1.11) | ×0.63 (×0.33 to ×1.21) |
| Rosetta           | ×1.01 (×0.93 to ×1.09) | ×0.98 (×0.85 to ×1.14) | ×0.97 (×0.63 to ×1.49) |
| pooled            | ×1.03 (×0.99 to ×1.07) | ×1.03 (×0.94 to ×1.13) | ×1.06 (×0.85 to ×1.31) |

The pooled ratio weights each map's log ratio by the inverse of its variance.
For seed 1 the maps agree with each other at 10:00; for seed 2 they do not
(the test that they are alike gives 0.21 and 0.02).

Seed 1 is no worse than the first policy on any map and better on Supreme
Isthmus, with a lead that grows with the minutes. Seed 2 is better only there.

**In fights.** On Supreme Isthmus seed 1 lost less at home by 10:00 than the
first policy (340 metal per team against 654) with a larger army (×1.16). On
All That Glitters its army at 10:00 was smaller (×0.73, ×0.58 to ×0.92), and
seed 2's too; neither lost more at home by then.

**What they build.** By 10:00 on Supreme Isthmus all three trainings build
fewer wind turbines, energy stores, light laser towers and fighter aircraft
than the first policy, and more tidal generators and construction turrets.
These counts do not separate seed 0 from the other two; its metal income is
lower from 10:00 on.

## What this does not show

- The games were played with the limits off and one order per decision. With
  the limits on and batches of orders the policies have not been compared.
- Three seeds are too few to say how often a training of this recipe plays
  worse than the first policy; one of three did.
- Why trainings that score alike play differently is not known. Nothing
  measured on replays separates seed 0 from the others.
