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
: The [army general](army-general-file.md), which places the whole army: the
  folder `models/NAME/`, or `none`.

`NAME` is a name in the data directory's `models/`, without a path or file
extension. Installing an army model or general does not turn it on: BARb
commands the army until a game sets the AI option `army_control` to `threats`
or `general`.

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
