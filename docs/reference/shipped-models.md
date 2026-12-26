# Which models the bot installs

[`shipped_models.toml`](../../reason8/bot/shipped_models.toml) names the
models of the released bot. `reason8 bot build` installs them by default, and
the [release](workflows.md#cutting-a-release) packs them. Training or
exporting another model does not change this choice. Only
[`bot promote --ship`](workflows.md#5-promote-it) or an edit of the file does.

The file has the format `reason8.shipped-models/1`. All three choices are
required:

`policy`
: The builders' policy, the network that gives builders and factories their
  orders: `models/NAME.r8onnx`.

`army_model`
: The army model, which answers threats: `models/NAME.r8army`, or `none`.

`army_general`
: The [army general](army-general-file.md), which commands the whole army: the
  folder `models/NAME/`, or `none`.

`NAME` is a name in the data directory's `models/`, without a path or file
extension. A build with an army general lets it command the army, unless a
game sets the AI option `army_control` to something else. On a map or with a
number of players the general does not know, BARb commands it
([when the general cannot play](in-game.md#the-bots-own-army-control)). In a
build without one, BARb commands the army. Installing an army model does not
turn it on: that takes `army_control=threats`.

## Try another model

`--policy`, `--army-model` and `--army-general` of
[`bot build`](workflows.md#exporting-for-the-bot-and-building-it) each replace
one choice for that build. They accept a name or a path, and the two army
flags also `none`. Give the build its own `--engine-copy` or `--short-name`,
so that the released bot stays installed.

`reason8_build.json` in the installed AI folder records the names and hashes
of the files that were used. Check it when in doubt, since the choice is by
name only: overwriting a file under a released name changes the next build.

## What `bot promote` checks

`bot promote` copies a candidate into `models/` only when:

- its format is one that this code reads;
- the hashes in an army general's `manifest.json` match its files;
- it has test vectors, example inputs with the right answers (or you pass
  `--allow-no-vectors`);
- it contains no path of the machine that exported it;
- the name is new (or you pass `--overwrite`).

It copies only the files the bot reads and, with a policy, the `.pt` file of
its training, which `policy gate` compares the next candidate with. It takes
the `.pt` file next to the policy, or the one that `--checkpoint` names:

- The policy must have been exported from it. Both files record the name and
  the time of the training.
- The same file may already be in `models/`. Another one of that name is
  replaced only with `--overwrite`.
- It may contain paths of the machine that trained it, since a release does
  not pack it.
- Without one, the policy is still installed and the output says what is
  missing. To add it later, promote the installed policy with `--checkpoint`.

[Promote it](workflows.md#5-promote-it) has the commands.

## How a model was made

A model's *provenance* is the list of commands that made it, each with its
commit and the SHA-256 of the files it read and wrote. A release
[publishes it](workflows.md#what-a-release-says-about-its-models). The format
is `reason8.provenance/1`:

| model        | file in `models/`      | first written by                          |
| ------------ | ---------------------- | ----------------------------------------- |
| policy       | `NAME.provenance.json` | `policy retrain`                          |
| army general | `NAME/provenance.json` | `army export-general`                     |
| army model   | `NAME.provenance.json` | nothing yet, only `--provenance` adds one |

`bot promote` finds the file next to the candidate and copies it along:

- `--provenance FILE` takes another file.
- `--benchmark FILE` adds the result of `eval scoreboard --json FILE`. It is
  refused unless the games played this very model. A policy counts under any
  name. An army general needs both its network and its `manifest.json`, so
  another bundle with the same network is refused, and so is a general that
  was installed while BARb commanded the army. A report of the army model is
  always refused, since the scoreboard does not yet say whether games played
  it.
- The provenance must name the candidate's SHA-256, for an army general that
  of its `manifest.json`. After you export a model again by hand, remove the
  old file.
- It may contain no path of the machine that made it.
- Another provenance of an installed model is replaced only with
  `--overwrite`. Adding a stage at its end needs no flag.
- Without one, the model is still installed and the output says "not
  recorded".

A fine-tuned policy's provenance starts with the samples and training of the
model it started from, if that has a provenance next to its `.pt` file.
