# When to pull a unit back

**The army controller passed both game screens at a death risk of 0.80.** In
24 full games against BARbLimited it won 9, lost 1 and drew 14. Seven wins
came on All That Glitters, two on Rosetta and none on Supreme Isthmus. *Keep
0.80 for the next comparison. Two seeds per map leave the size of the gain
uncertain.* These games tested BARb under human command limits.

## What the models learned

The network that places each army class trained on **1,738 clean games,
2,219,688 moments and 508,117 adjustable weights**. Earlier runs varied
network size and training length. Placement stopped improving around step
9,000 of 12,016. Its prediction error was 5.34 in training and 5.50 on games
kept out of training. On 13 such games it reduced the distance to the players'
positions at 60 seconds by 22.9% compared with staying put. Only two games
came from Rosetta. *Following players more closely need not win games.*

The retreat trees predict death 2-20 seconds after a hit. Training excludes
units that died in the first two seconds and units that moved back or received
a retreat order within ten seconds. **The trees trained on 8.30 million
moments, about 128 per tree node.** Prediction error (log loss, lower is
better) reached 0.4923 in training and 0.5100 on held-out games. It improved
by only 0.00036 over the last 100 of 600 rounds. We checked 100, 300 and 600
rounds and compared tree depths 3 and 6. We pooled the validation and test
games to choose depth 6. *That leaves no independent replay test. A death
prediction cannot tell us which units retreat saves.*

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

## Reproduce the models

Use the frozen clean match lists for the general (1,738 training games and 13
validation games), the corresponding policy and army tables and a fresh output
directory. For games in separate tables, repeat extraction with `--policy` and
`--army` and the matching subset of IDs. The packer reads all completed games
in each split. The retreat extract uses the frozen clean game table with 2,174
state exports in format 8.

```sh
uv run python -m tools.army_general_data GAMES --split train --matches $(cat train.txt)
uv run python -m tools.army_general_data GAMES --split validation --matches $(cat heldout.txt)
uv run python -m tools.army_general_train pack GAMES PACKED
uv run python -m tools.army_general_train fit PACKED RUN --width 64 --blocks 6 \
    --steps 12016 --checks 8 --emd 0.9 --home 0.3
uv run python -m tools.export_army_general GENERAL --run RUN --packed PACKED
uv run python -m tools.learned_retreat_data players DATA/players-all \
    --clean-games CLEAN/games.parquet
uv run python -m tools.learned_retreat_train DATA --general GENERAL --out MODEL
```

Install `MODEL` with `bot build --army-general MODEL`. For a comparison with
training inputs, play with `army_control=general` and `log_inputs=on`. Use
`bot check --state` for placement. For retreat, point `RESULTS` at the parent
of the evaluation's `games` directory.

```sh
uv run python -m tools.learned_retreat_data bot EXTRACT --results RESULTS
uv run python -m tools.learned_retreat_parity EXTRACT --trees MODEL/retreat_trees.json
```

On two saved games, the evaluators agreed within 0.00000015 on identical
inputs. Rebuilding inputs changed 6 of 2,545 matched whole-second decisions at
0.80. The largest risk difference was 0.121. *The replay combines each
second's damage, so it cannot check every live half-second decision.*
