# When to pull a unit back

**The army controller passed both game screens at a death risk of 0.80.** In
24 full games against BARbLimited it won 9, lost 1 and drew 14. Seven wins
came on All That Glitters, two on Rosetta and none on Supreme Isthmus. *Two
seeds per map leave the size of the gain uncertain.* These games tested BARb
under human command limits.

**The bot now plays 0.50, because the general that ships was confirmed at that
cut.** Whether 0.50 beats 0.80 with this general was not tested. With an
earlier general that did not decide pushes, 48 starts against stock BARb gave
4 wins, 5 losses and 39 draws at 0.50, and 5, 8 and 35 at 0.80. At 0.50 the
army traded better: over the first 20 minutes it destroyed 1.105 enemy army
metal per metal lost, against 0.837. *The lower cut saves units. It has not
been shown to win games by itself.*

## What the models learned

The network that places each army class, `army_general_v4`, learned from
**3,309 of 3,310 clean games: 4,243,880 moments before 18:00 for 3,252,909
adjustable weights** (128 wide, 10 blocks), and 1,553,329 moments of the
winning side after 18:00, which made 39% of every batch. It was trained for
24,032 steps: 5.8 passes as the training counts them, over the moments before
18:00 alone; with the late moments taking 39% of each batch, 3.5 passes over
those and 6.2 over the late ones. **It was no longer improving on the held-out
games when training ended.** Over the last three of its eight checks the
held-out loss stayed at 5.63 while the training loss fell from 5.42 to 5.37,
and with the army's own positions hidden, as in half of the examples, the
held-out loss rose from 7.14 to 7.20. Only the distance to the players'
positions at 60 seconds still fell a little, from 952 to 949 map units, 23.7%
less than staying put (1,244). The held-out games were scored before 18:00
only: none of the late moments that are 39% of its examples was scored on
held-out games. Its size was compared on the same inputs plus where the army's
units were already going (`own_heading`), which the shipped version is not
told: on all the games, main's size (64 wide, 6 blocks) trained as long did
slightly worse on the held-out games (loss 5.44 against 5.38, distance 904
against 888). On the 1,738 games main's general learned from, the larger one
had the higher held-out loss (5.86 against 5.57) at about the same distance
(920 against 924): it needs the whole set. Longer training was not tried. It
reads what else the team knew besides its units
([`army-general-file.md`](../reference/army-general-file.md#format-3)), and is
not told where its units are already going
([why](../reference/evaluation.md#phase-3-against-barblimited)). A second head
learned where players send new units at birth; only training uses it, the
export leaves it out and the library never reads it. *Following players more
closely need not win games: the game results are in
[`evaluation.md`](../reference/evaluation.md#phase-3-against-barblimited).*

The earlier general, `army_general_v3_scouts`, trained on 1,738 clean games
and 508,117 weights.

The retreat trees predict death 2-20 seconds after a hit. Training excludes
units that died in the first two seconds and units that moved back or received
a retreat order within ten seconds. **The trees trained on 8.30 million
moments, about 128 per tree node.** Prediction error (log loss, lower is
better) reached 0.4923 in training and 0.5100 on held-out games. It improved
by only 0.00036 over the last 100 of 600 rounds. We checked 100, 300 and 600
rounds and compared tree depths 3 and 6. We pooled the validation and test
games to choose depth 6. *That leaves no independent replay test. A death
prediction cannot tell us which units retreat saves.*

## Checking worker retreats in replays

**Worker predictions can now trigger retreats in play.** To add them to a
general that already has army retreat trees, use fresh directories and the
same policy table throughout.

```sh
uv run python -m tools.learned_retreat_data players "$RUN/workers" --workers
uv run python -m tools.learned_retreat_train "$RUN" --workers --players workers \
    --general "$GENERAL" --out "$OUT"
```

Workers need `queues.parquet`. The policy identifies mobile commanders,
constructors and resurrection units. Flight takes precedence over
resurrection. Non-flying resurrection units without a build list include
submarines. Other non-flying constructors include ships and decoys. The two
models use the
[existing inputs](../reference/army-general-file.md#optional-worker-retreat-predictions).
Each keeps its best validation round out of 300 at depths 3 and 6.

`worker_retreat_report.json` compares the first warning with 80% health on
whole fights without a pullback, including the final two seconds. A fatal
fight ends in death within 20 seconds of the last hit. For each role, keep the
highest cut from 0.05 through 0.95 in steps of 0.05 that catches at least one
fatal fight on validation. It must catch at least as many fatal fights as the
health rule without more false alarms. Freeze it for test games. Air stays
disabled. The report includes failed candidates and results by map.

For a separate replay check, extract `bot` with `--workers --results RESULTS`
and pass its directory to training with `--bot`. These comparisons measure
warnings, not actual orders or lives saved. A live trial needs a log that
confirms worker mode and the thresholds in force.

## Game results

At 20.5 minutes, the 60 matched games per controller covered three maps, ten
seeds and both sides. At 0.80 the bot destroyed 0.973 enemy metal per metal
lost. The health rule reached 0.955. The paired difference of 0.018 had a 95%
interval from -0.062 to 0.093. The 0.85 cut failed at 0.815. At 0.80 the bot
built 1.163 times its opponent's metal by minute 10 and 1.583 times by minute
20\. The rule reached 1.142 and 1.486 respectively.

**The 0.80 games had 14 enemy commander deaths in 60 games, or 0.23/game.**
The earlier count repeated each death across players and overlapping time
windows. Count each death once. The short screen also used overlapping windows
for metal trades, so its ratios differ in scope from full games.

The 45-minute screen used both sides and faction orders. The baseline with
BARb commanding the army won 5, lost 0 and drew 19. With the new controller,
58 of 70 enemy commanders that survived draws took no recorded damage from
Reason8. *The remaining problem is reaching those commanders late in games.*

## Which data the screens used

**Both screened models predate the following query corrections.** The existing
`general.onnx` and retreat trees retain their original training until
retrained. Rebuild the samples and packed arrays before training new models.
The screen results above apply to the existing models.

- The general now sees only the event kinds known at the first trigger in a
  five-second interval. On saved match 9911480 this removed later kinds from
  194 of 1,361 moments. All other fields, cells and targets matched.
- Retreat histories now follow each finished unit under one owner. On two
  saved games this kept all 11,212 hit seconds and recovered one before the
  first snapshot. Earlier positions changed two health histories and nearby
  army counts. Restricting attacker positions to active structures also
  corrected movement and order labels. No death label changed in these games.

## Train with the same games and settings

**The frozen `army_general_v4` predates the ownership, sight and radar
corrections.** Rebuilding examples gives a new training set. A transferred
unit now contributes to one player at a time. Only the player who owned the
unit at completion supplies its first destination. The general uses the
position where an enemy entered sight until the next visible sample. It
forgets contacts of unknown type two minutes after they leave radar.

Use fresh output directories. Both splits read the same state exports and
replay commands. The policy table supplies the unit vocabulary, game versions
and map spots. The army table used in the original training can still count
mobile interceptors as artillery. Keep the old model and its files together
for comparisons.

Refresh the unit classes in a separate data directory or after stopping
readers of the old one. Keep the original game lists. The clean-games table
must cover every game on them. After a new batch of simulations, recheck
takeovers before extracting examples.

```sh
D=${REASON8_DATA_DIR:-data}
LISTS="$D/models/army_general_v4/games"
uv run reason8 analysis army --classes-only
uv run reason8 clean-games --state-only
uv run python -m tools.army_general_data GAMES --whole-games --split train \
    --matches $(cat "$LISTS/train.txt")
uv run python -m tools.army_general_data GAMES --whole-games --split validation \
    --matches $(cat "$LISTS/validation.txt")
uv run python -m tools.army_general_train pack GAMES PACKED \
    --placed-classes 9 --last-losing-minute 18
uv run python -m tools.army_general_train fit PACKED RUN --width 128 --blocks 10 \
    --steps 24032 --checks 8 --seed 0 --emd 0.9 --home 0.3 --without heading \
    --births 0.5 --late-share 0.39 --checkpoint STATE
uv run python -m tools.export_army_general GENERAL --run RUN --packed PACKED \
    --unit-classes GAMES/unit_kinds.parquet
```

The retreat extract uses a separate frozen clean game table with 2,174 state
exports in format 8. Here `RETREAT_CLEAN` names its directory.

```sh
uv run python -m tools.learned_retreat_data players DATA/players-all \
    --clean-games RETREAT_CLEAN/games.parquet
uv run python -m tools.learned_retreat_train DATA --general GENERAL --out MODEL
```

The first extract after the unit classes change reads the unit files of every
game version for what enemies are shown as, which takes over a minute. It
keeps the result in `answering/unit_disguises.parquet`.

Install `MODEL` with `bot build --army-general MODEL`. For a comparison with
training inputs, play with `army_control=general` and `log_inputs=on`. Use
`bot check --state` for placement. For retreat, point `RESULTS` at the parent
of the evaluation's `games` directory.

```sh
uv run python -m tools.learned_retreat_data bot EXTRACT --results RESULTS
uv run python -m tools.learned_retreat_parity EXTRACT --trees MODEL/retreat_trees.json \
    --cut 0.50
```

Give `--cut` the cut the games were played with. The default is 0.50, which
evaluation games play. The tool refuses a game whose log is missing, names
another cut or was not read whole. On two saved games, the evaluators agreed
within 0.00000015 on identical inputs. Rebuilding inputs changed 6 of 2,545
matched whole-second decisions at 0.80. The largest risk difference was 0.121.
*The replay combines each second's damage, so it cannot rebuild the inputs of
the library's half-second checks.* The tool evaluates the trees on those
logged rows and reports them apart, as `bot check --general` does for every
logged row.
