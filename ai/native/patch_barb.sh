#!/usr/bin/env bash
# Put one patch of ours into BARb's sources, whatever an earlier build or an
# edit, staged or not, left in the files it changes: each comes out as in the
# BARb commit with the whole patch on it. A file that is already so keeps its
# time, so that Ninja compiles only what changed. No other patch may change the
# same files.
#
#   ai/native/patch_barb.sh <BARb checkout> <BARb commit> <patch>
set -euo pipefail

barb=${1:?BARb checkout}
commit=${2:?BARb commit}
patch_file=${3:?patch}
mapfile -t files < <(sed -n 's|^+++ b/||p' "$patch_file")

expected=$(mktemp -d)
trap 'rm -rf "$expected"' EXIT
for file in "${files[@]}"; do
	mkdir -p "$expected/$(dirname "$file")"
	git -C "$barb" show "$commit:$file" >"$expected/$file"
done
patch -s -d "$expected" -p1 <"$patch_file"
rsync --checksum --recursive "$expected/" "$barb/"
