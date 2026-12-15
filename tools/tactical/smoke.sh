#!/usr/bin/env bash
# Run in the experiment directory after the training settings are frozen.
set -euo pipefail

setting=$(python -c 'import json; print(json.load(open("winner.json"))["full"]["tactical_officer"])')
cut=$(python -c 'import json; print(json.load(open("winner.json"))["full"]["general_retreat_cut"])')
parser=$HOME/data/tools/sdfz-demo-parser-5.15.1
python -m reason8.cli bot game --map "All That Glitters v2.2.3" \
	--game "Beyond All Reason test-32018-ad135b9" --minutes 10 --seed 1 \
	--ai Reason8 --opponent BARb --ai-option army_control=general \
	--ai-option general_retreat=learned --ai-option general_retreat_cut="$cut" \
	--ai-option log_inputs=on --ai-option tactical_officer="$setting" --out smoke-script.txt
python -m reason8.cli headless run --engine-dir candidate --data-dir "$HOME/data/bar" \
	--threads 1 --speed 100 --timeout 1200 --snapshots --out smoke.jsonl \
	--keep --run-dir smoke smoke-script.txt >smoke.run
LD_LIBRARY_PATH="$parser:${LD_LIBRARY_PATH:-}" python -m reason8.cli bot check \
	smoke/demos/*.sdfz --infolog smoke/infolog.txt --state smoke.jsonl \
	--max-decision-ms 50 --policy-table policy \
	--policy candidate/AI/Skirmish/Reason8/0.1/reason8/policy.r8onnx \
	--parser "$parser/sdfz-demo-parser" >smoke.check
