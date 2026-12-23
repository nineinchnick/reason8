# Which models the bot installs

[`shipped_models.toml`](../../reason8/bot/shipped_models.toml) names the
models that `reason8 bot build` installs by default. Change it only when
choosing a release. Training and exporting a new model under a different name
leave that choice alone. Run `uv run reason8 bot build --help` to see the
defaults without installing the game or downloading the models.

The format is `reason8.shipped-models/1`. All three choices are required. Use
names under `$REASON8_DATA_DIR/models/` (by default `data/models/`), without
paths or file extensions.

- `policy` names the `.r8onnx` file for builder and factory orders.
- `army_model` names the `.r8army` file for answering threats. Use `none` to
  leave it out.
- `army_general` names the folder for the
  [army general](army-general-file.md). Use `none` to leave it out.

## Try a candidate

Add `--policy candidate` to the
[build command](workflows.md#exporting-for-the-bot-and-building-it) to try
`models/candidate.r8onnx`. Give the candidate a separate `--short-name` or
engine copy to keep the installed release intact. Each of `--policy`,
`--army-model` and `--army-general` overrides just its own choice for that
build. Each accepts a name or an explicit path. Both army flags also accept
`none`. To install BARb under the same limits with no models, use
`--limits-only`.

Check `reason8_build.json` in the installed AI folder for the names and hashes
the build actually used. The release manifest selects names only. Overwriting
a file under a released name changes what the next build installs.

## Export and promote a candidate

Export an army general under the `reason8` CLI, bundling and verifying learned
retreat files from an existing general folder when needed:

```sh
uv run reason8 army export-general data/models/army_general_v5_run \
  --packed data/cache/army_general_packed \
  --out data/scratch/army_general_v5 \
  --unit-classes data/cache/army_general_games/unit_kinds.parquet \
  --retreat-from army_general_v4
```

Promote a validated candidate into `$REASON8_DATA_DIR/models/`, optionally
updating `shipped_models.toml` and pushing `models` to S3:

```sh
uv run reason8 bot promote --army-general data/scratch/army_general_v5 \
  --name army_general_v5 --ship --sync-dry-run
```

`reason8 bot promote` checks the format header, internal SHA-256 digests in
`manifest.json`, companion test vectors (unless `--allow-no-vectors`), and
local filesystem path hygiene before copying atomically into
`$REASON8_DATA_DIR/models/`. It refuses to overwrite an existing released name
unless `--overwrite` is passed. Use `--policy <file.r8onnx>` or
`--army-model <file.r8army>` for the other model types, and `--sync` instead
of `--sync-dry-run` to upload to S3.
