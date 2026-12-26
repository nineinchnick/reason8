# 0005. Start from human replays, then learn to win by playing

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

The bot is meant to challenge human players while playing under the
constraints they have ([ADR 0004](0004-play-under-human-like-limits.md)): it
should try to win, and what makes it interesting is the strategies it uses.
BAR's own AI, BARb, plays from hand-written rules and tables and has no
strategy to speak of.

Learning to win from nothing needs far more games than we can simulate: Apex,
a BARb fork, tried several outcome-driven methods and found that telling a 10%
difference in game score apart takes about 1,100 paired games
([`related-work.md`](../research/related-work.md)). Hundreds of thousands of
public human replays exist, with match metadata and player ratings
([`dataset.md`](../reference/dataset.md)), and every decision in them is a
labelled example. Replays are therefore the way to skip the long first phase
of learning, not the goal.

Copying players is not enough on its own. A model that predicts the next order
of held-out games better did not play better: the whole-game model got 61.8%
of orders right against 56.9% for the model of the openings, and the bot
playing it built less, 83% of stock BARb's metal value at 10:00 against 91%
for the openings' model with BARb taking over at first contact
([`whole-game-model.md`](../research/whole-game-model.md#the-models-bot-with-and-without-the-limits)).
The player's rating as an input changed nothing measurable. A copy of an
average player also has no reason to prefer what wins, and each choice no
player made leads to states no player was in.
[Machine-learning terms](../reference/architecture.md#the-terms).

## Decision

Learn in two stages:

1. **Imitation.** Train the policy to predict what players did in a situation,
   from public replays of human games, so that it starts with human strategies
   and plausible play.
2. **Improvement by playing.** Let the bot play headless games and learn from
   their outcomes, starting from the imitation policy and under the human-like
   limits, so that it prefers what wins. Who won, which the replays also
   record, is the signal; economy and what a team has built are earlier, less
   noisy ones.

**When the second stage starts.** Do not wait for pure imitation to beat or
hold its ground against BARb before using outcome signals — empirical runs
show pure behavioral cloning stalls mid-game and fails completely for army
control (where 90% of human clicks are plain `MOVE` orders without combat
micro). Outcome-driven learning starts now along three progressive steps,
anchored to human play (for example via a KL penalty toward the imitation
policy) so the bot keeps human-like strategies:

1. **Offline outcome shaping on replays and existing bot games:** reweight
   training losses so high-leverage macro, factory and defence choices are not
   drowned out by routine widget clicks; fine-tune on top-performing winning
   games; and add a value head (predicting win probability or five-minute
   economy lead) to rerank or weight candidate actions. Causal outcome shaping
   may also change the builders' orders from minute 0:00: the bot logs the
   random draws it makes among orders, so how its games go after different
   draws shows what a choice causes, not only what goes with winning. The new
   probabilities may move from the policy anchored to human replays only up to
   a small KL budget (such as 0.02 nats; KL measures how far one model's
   probabilities are from another's). Each such change still reports the
   checks of how human the openings look.
2. **Mid-game branches for the army**
   ([ADR 0019](0019-check-fixed-situations-with-scripted-scenarios.md)):
   continue real 8v8 games between AIs from chosen moments and train the army
   general's push plan on how they turn out. Branches supplement the scripted
   scenarios, which check the army but never train it.
3. **Whole-game self-play / reinforcement learning** once full-game win-rate
   evaluation is in place.

## Consequences

- We need a replay pipeline: selection, polite download, parsing, and
  re-simulation for game state.
- Prediction of held-out games stays a development measure
  ([ADR 0016](0016-evaluate-on-held-out-games.md)); whether the bot succeeds
  is measured in the game
  ([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)).
- The second stage needs many games. A 20-minute game of 8 against 8 costs
  about six minutes of a core and about $0.006 on spot instances
  ([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)), so thousands of
  games are affordable and millions are not: the method has to learn from few
  games, and how is open (ranking candidate orders with a model of who wins,
  weighting imitation by outcome, reinforcement learning on top).
- Winning must not cost the constraints: the limits of ADR 0004 are part of
  the game the bot learns to win.
- Strategies have to stay distinct and coherent through a game. The policy can
  be told which one it plays; the bot plays one trained without that, since
  how to summarise a strategy is not settled (ADR 0006).
