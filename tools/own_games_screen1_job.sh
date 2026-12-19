#!/usr/bin/env bash
# One job of Screen 1 of learning army targets (tools/own_games_screen1_jobs.sh): both games
# of one seed on one map with one faction order, to 20:30 against stock BARb with the draw
# and hold on and the general's inputs logged.
#
#     tools/own_games_screen1_job.sh ENGINE_VARIANT DRAW_OPTION 'SEED|MAP|SIDES'
#
# Run again after a stop or a failure, it keeps the games that ended well and plays the
# others again: `eval games` resumes a game from its result.json, also one that timed out
# or desynchronised, and refuses a folder without a readable one.
set -euo pipefail

variant="$1"
draw_option="$2"
IFS='|' read -r seed map sides <<<"$3"
bar="$REASON8_DATA_DIR/bar"
engine="$bar/engine-variants/$variant"
out="$REASON8_JOB_DIR/games"

# the host's engine copy, which the submission did not see
python3 "$(dirname "$0")/own_games_screen1_check.py" option "$engine" "$draw_option"
mkdir -p "$out"
find "$out" -mindepth 1 -maxdepth 2 -type d -name '*-[ab]' -print0 |
	while IFS= read -r -d '' game; do
		if ! python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("ok") is not True)' \
			"$game/result.json" 2>/dev/null; then
			rm -rf "$game"
		fi
	done
# shellcheck disable=SC2086 # the sides are two words
reason8 eval games --data-dir "$bar" --game "Beyond All Reason test-32018-ad135b9" \
	--engine-dir "$engine" --map "$map" --sides $sides --seeds "$seed-$seed" \
	--opponent BARb --minutes 20.5 --jobs 2 \
	--ai-option army_control=general --ai-option log_inputs=on --ai-option "$draw_option" \
	--out "$out" >"$out/run.log" 2>&1
