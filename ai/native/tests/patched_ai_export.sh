#!/usr/bin/env bash
# Write BARb's AIExport.cpp as committed with a patch of ours on it, and its
# header, into a folder of the tests. The checkout itself is left as it is.
#
#   ai/native/tests/patched_ai_export.sh <BARb checkout> <patch> <folder>
set -euo pipefail

barb=${1:?BARb checkout}
patch_file=${2:?patch}
folder=${3:?folder}

mkdir -p "$folder/src"
for file in src/AIExport.cpp src/AIExport.h; do
	git -C "$barb" show "HEAD:$file" >"$folder/$file"
done
patch -s -d "$folder" -p1 <"$patch_file"
