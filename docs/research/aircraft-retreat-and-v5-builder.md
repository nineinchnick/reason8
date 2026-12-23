# Which aircraft to pull back and what the v5 builder can change

**Gunships hover, so staying under fire is measurable. Fighters and bombers
can turn home during an ordinary attack pass.** Counting that turn as a
retreat would teach the wrong lesson. *Test gunships alone in the existing
death-risk model once orders reach units reliably.* Faster delivery has yet to
show a gain in full games.

**The v5 builder samples already let the player pause a factory and reclaim a
building.** These actions could free metal for later factories. Neither
explains the first factory. *Check Cortex vehicle orders at the front and
aircraft orders in air seats before changing how the player draws orders.*
Neither proposal has demonstrated a gain in wins.

## What damaged aircraft do

The [retreat model](learned-retreat.md) combines small trees of yes-or-no
questions to predict death within 20 seconds of a hit for units that stay.
**It learned from 8.30 million examples, about 128 per tree node.** Error was
0.4923 in training and 0.5100 on held-out games. Lower is better. The last 100
of 600 rounds gained only 0.00036. The comparison of depths three and six used
both validation and test games to choose six. *No independent replay test
remains for those trees.*

**The model rates six ground and naval classes. Aircraft count as neighbours
but never receive a risk score.** With the general in control, BARb's normal
damage response no longer runs. BARb itself uses health thresholds and local
danger to send aircraft towards shelter near a factory. Reason8 already has
that route and construction turrets can repair aircraft there. The audited
game version offers no automatic air repair pad.

The game audit counted recovery from below 50% health to at least 95%. The
human replay study counted an order away within ten seconds of first falling
below half health. **These measure different things.**

| Aircraft | Reason8 recovered | BARb recovered | Human order away |
| -------- | ----------------: | -------------: | ---------------: |
| Gunship  |              2.3% |          61.0% |             3.6% |
| Bomber   |              0.5% |          28.8% |             2.7% |
| Fighter  |              1.2% |          20.4% |             5.4% |

**Median gunship life was 75 seconds for Reason8 and 695 for BARb.** Yet
aircraft that died after falling below half health accounted for 81% of BARb's
aircraft spending and 75% of Reason8's. Of the 44,800 metal Reason8 lost per
game after that point, only about 11,700 was gunships. *Measure useful life
and damage per metal lost. Treating every damaged plane as recoverable would
greatly overstate the opportunity.*

## Why only gunships fit the first test

**In 600 human games, 96.9% of 16,440 gunships that fell below half health
died within five minutes.** Few players ordered them out. Those that got
orders may already have had a better escape route. *Learn from what happened
when units stayed.* The older extract lacked its settings, so repeat the
counts before training.

Exclude nonpositive health. **Crashing planes accounted for 61% of fighter hit
seconds.** For the remaining observations, require survival for two seconds
and no order or movement away within ten. One unit can contribute many hit
seconds.

| Aircraft | Hit seconds staying | Death within 20 s |
| -------- | ------------------: | ----------------: |
| Gunship  |              94,657 |             60.3% |
| Bomber   |              90,445 |             80.0% |
| Fighter  |             304,494 |             77.3% |

**Gunship risk rose from 45.7% at three-quarters health or better to 88.4%
below a quarter.** At 25% to 49% health, bomber and fighter death rates
already reached 85.6% and 83.4%. *With rates near the shared 0.80 cutoff and
attack turns that look like withdrawals, those classes risk leaving on first
contact.* Their averages alone cannot predict how often this would happen.

*Add one rated class to the retreat table.* Keep the general's nine classes,
the 20 retreat inputs, the evaluator and the same cutoff. Keep other aircraft
as neighbours. This avoids separate trees and hand-written health rules. If
distinguishing anti-air from other threats reduces gunship prediction error by
at least 0.01 on unseen games, test the extra inputs separately.

**Order delivery remains a prerequisite.** In a later 12-start test, giving
retreats priority cut deaths before delivery from 46.67% to 31.45%, yet 80.44%
of retreats still waited or never arrived. Commander kills fell from 25 to 9
and both wins became draws. *Keep the comparison build fixed and check that
the orders reach gunships before judging the model.*

1. Require lower error than health alone. In each tenth of predicted risk,
   require deaths within five percentage points of predictions. Allow at most
   0.002 extra error on ground and naval units. If more than half of hits at
   75% health or better trigger retreat, stop.
2. Check Python against the game library. In a scenario with anti-air, play
   ten games each with existing trees, new trees and BARb's thresholds as a
   temporary comparison. Require a gain in gunship damage per metal lost
   beyond run-to-run variation. If neither change helps, examine routing and
   grouping.
3. In 12 full starts per model, require at least twice the median gunship
   lifetime and more aircraft damage per metal lost. Stop for a drop over
   three points in built metal relative to BARb at 10:00 or 20:00, any action
   budget violation or a retreat check over 50 ms. *This roughly 2.5-hour CPU
   test cannot establish a win rate.*

## Why use v5 samples for the builder?

**`policy_samples_v5` uses format `reason8.policy-samples/4`.** It adds five
inputs about unfinished work and factory activity, twelve about what the team
knows, and two answers to the shipped v4 model's vocabulary.

`stay_idle`
: The player can leave a first-tier factory costing under 1,500 metal idle for
  30 seconds. Training checks factories after 15 idle seconds and every 30
  seconds thereafter. It keeps one in five checks at weight five. The audit
  found 92,900 metal per game going to late first-tier production. *Check how
  much moves to third-tier units and how much simply goes unused.*

`reclaim_unit`
: The player can order a capable commander or constructor to reclaim an owned
  stationary structure. Other reclaims keep their old answer. The game allows
  this only as the first order on the first attempt when it already ranks
  first before recent failures suppress other choices. *Count actual targets
  as well as predictions.*

**Historical v6 (format `/5`) extended waiting to every builder at every
decision.** Its 24.5 million examples cost seven hours and 209 GB to build. On
ordinary orders, log loss rose by 0.4 nats. This error score penalizes the
model when it gives the human order a low probability. *Test that wider choice
separately.* It serves the
[construction design in ADR 0007](../decisions/README.md#learning) and differs
from the [proposed v6 site model](model-architecture-review.md).

## Why Cortex opens fewer vehicle plants

**The v4 model still improved at the end of training**
([training comparison](model-architecture-review.md)). Stage 1 copies players.
Stage 2 gives some outcomes and actions more weight, with the same 1.8
multiplier for all first-tier factories. Across commander decisions, Cortex
vehicle plant (`corvp`) probabilities summed to **615 expected orders against
461 human orders**. Of that probability, 41% fell below the
[5% draw cutoff](opening-draws.md). After rescaling, 393 expected orders
remained. *Pooling all decisions hides the first factory.*

A follow-up checked the first factory order on **7,150 unseen player starts**
and matched the benchmark's map and seat mix. At the human decision, among
factory choices, Cortex vehicles went from **10.85% in Stage 1 to 11.50% in
Stage 2 and 10.16% after the cutoff**, versus 12.41% human. The cutoff
explains only part of the gap. Live play also depends on earlier orders,
queues and which building finishes.

A separate comparison matched 353 replays to 192 live Cortex seats.
Completions count every factory through 20:00 per eight players.

| Factory  | Human first | Live first | Human completed | Live completed |
| -------- | ----------: | ---------: | --------------: | -------------: |
| Vehicle  |      12.51% |      5.73% |            2.64 |           0.96 |
| Aircraft |      11.91% |     10.42% |            2.92 |           1.79 |

**Humans reclaimed 788 of 1,431 opening Cortex bot labs by 20:00.** After
reclaim they started 0.75 vehicle and 1.04 aircraft plants per eight players
in the matched mix. *That sequence cannot show how many they would have built
anyway.* Check vehicle choices on Supreme Isthmus front seats and aircraft
queues on Rosetta air seats. Avoid faction quotas or a blanket cutoff change.

*Test waiting separately from reclaim before retraining.* The saved
`v5_awareness` model used 9.68 million examples for 668,829 weights. After the
same ten plus two passes as v4, held-out loss still fell from 0.6460 to
0.6418. Different weights for orders make its 0.7894 training loss hard to
compare. The study did not vary size or training length.

**On 25 validation games, only that model passed all 24 checks.** It ranked
reclaim first on just 32 of 445 lab decisions. Check all 406 validation games
before relying on it. In 12 starts alongside v4, look for a gantry by 30:00 in
at least four starts, 246,000 metal of third-tier production in total and five
wins. Keep the same three-point economy guard as for gunships. Only then
compare 48 fresh starts.
