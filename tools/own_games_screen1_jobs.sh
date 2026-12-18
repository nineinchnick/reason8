#!/usr/bin/env bash
# The games of Screen 1 of learning army targets from our own games, as jobs of the
# queue on Fractal: does the target the player draws change how the fight goes?
#
# Each job plays one seed on one map with one faction order, both sides (games a and b),
# so two engines at once, to 20:30 against stock BARb with the draw and hold on. Nine
# seeds on three maps in both faction orders make 54 jobs and 108 games: the smallest
# balanced set of at least the 100 games the plan budgets. They run on the MacBook VM,
# which takes data-collection rounds, and each job's folder comes back to Fractal as a
# result. The games log the general's inputs (log_inputs=on), which the training examples
# are taken from: measure one logged game's folder before the batch is queued, since the
# 45 MB a game of the games without them does not hold.
#
# Prints the items and the command; adds the jobs only with ADD=1, and only once
# ENGINE_VARIANT, COMMIT and SMOKE_GAME are set and pass the checks of
# tools/own_games_screen1_check.py: the Reason8 installed in Fractal's engine copy has the
# option general_missions with the item draw, and SMOKE_GAME, one game played with it,
# ended well and logged draws, their releases and the general's inputs. Run from the
# repository:
#
#     tools/own_games_screen1_jobs.sh             # look
#     ADD=1 tools/own_games_screen1_jobs.sh       # add to the queue
set -euo pipefail

# The AI option that turns the draw and the hold on, as KEY=VALUE: the rebuilt army general
# adds it, and the checks refuse any other.
DRAW_OPTION="${DRAW_OPTION:-general_missions=draw}"
# The engine copy with the rebuilt general's AI installed, under bar/engine-variants.
ENGINE_VARIANT="${ENGINE_VARIANT:-}"
# The commit whose tree the jobs run: the one the engine copy was built from.
COMMIT="${COMMIT:-}"
# One game played with the option (`eval games`' game folder), checked before the batch.
SMOKE_GAME="${SMOKE_GAME:-}"
BATCH="${BATCH:-targets-screen1}"
SEEDS=(201 202 203 204 205 206 207 208 209)
MAPS=("Supreme Isthmus v2.1" "All That Glitters v2.2.3" "Rosetta 1.4.4")
ORDERS=("Armada Cortex" "Cortex Armada")
# What one job of two engines needs: as the general's games against stock BARb took.
THREADS=3
MEMORY_GB=14
ENGINES=2
HOST=orb

items="$(mktemp -p "${REASON8_DATA_DIR:-data}/scratch" own-games-screen1.XXXXXX.txt)"
trap 'rm -f "$items"' EXIT
for seed in "${SEEDS[@]}"; do
	for map in "${MAPS[@]}"; do
		for order in "${ORDERS[@]}"; do
			printf '%s|%s|%s\n' "$seed" "$map" "$order" >>"$items"
		done
	done
done

# The job (tools/own_games_screen1_job.sh, from the commit's tree) keeps the games that
# ended well when it runs again and checks the draw option in the host's engine copy.
command="bash tools/own_games_screen1_job.sh '$ENGINE_VARIANT' '$DRAW_OPTION' '{item}'"

echo "$(wc -l <"$items") jobs of $ENGINES games each:"
cat "$items"
echo
echo "command:"
echo "$command"

if [[ "${ADD:-0}" != 1 ]]; then
	exit 0
fi
for name in ENGINE_VARIANT COMMIT SMOKE_GAME; do
	if [[ -z "${!name}" ]]; then
		echo "set $name before adding the jobs" >&2
		exit 2
	fi
done
check="$(dirname "$0")/own_games_screen1_check.py"
python3 "$check" option "${REASON8_DATA_DIR:-data}/bar/engine-variants/$ENGINE_VARIANT" \
	"$DRAW_OPTION" || exit 2
uv run python "$check" smoke "$SMOKE_GAME" "$DRAW_OPTION" || exit 2
# A batch is added once: the queue names each job by when it was added, so adding it
# again would play every game twice.
jobs="${REASON8_DATA_DIR:-data}/jobs"
if grep -lqs "\"batch\": *\"$BATCH\"" "$jobs"/{queued,running,done,failed}/*.json; then
	echo "the queue already has jobs of the batch $BATCH: cancel them or set BATCH" >&2
	exit 2
fi
uv run reason8 jobs add --name "$BATCH" --host "$HOST" --engines "$ENGINES" \
	--threads "$THREADS" --memory-gb "$MEMORY_GB" --commit "$COMMIT" \
	--result games --each-line "$items" "$command"
