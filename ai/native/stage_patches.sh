#!/usr/bin/env bash
# Puts our patches on BARb's sources. Every file a patch touches becomes BARb's own
# version with the patches applied in order, and is rewritten only when that differs from
# what is there, so Ninja rebuilds only what changed. A file an earlier build patched and
# no patch touches now goes back to BARb's version. What a file holds depends only on the
# patches given, never on what a build of another branch left in the work directory.
#
#   ai/native/stage_patches.sh <BARb dir> <patch>...
set -euo pipefail

barb=$1
shift
record=$barb/.reason8-patched
staging=$(mktemp -d "$(dirname "$barb")/reason8-patches.XXXXXX")
trap 'rm -rf "$staging"' EXIT

mapfile -t files < <(sed -n 's|^+++ b/||p' "$@" | cut -f1 | sort -u)
for file in "${files[@]}"; do
	mkdir -p "$staging/$(dirname "$file")"
	git -C "$barb" show "HEAD:$file" >"$staging/$file"
done
for patch_file in "$@"; do
	patch -s -d "$staging" -p1 --no-backup-if-mismatch <"$patch_file"
done
for file in "${files[@]}"; do
	if ! cmp -s "$staging/$file" "$barb/$file"; then
		cp "$staging/$file" "$barb/$file"
	fi
done
if [ -f "$record" ]; then
	while IFS= read -r file; do
		if printf '%s\n' "${files[@]}" | grep -qxF -- "$file"; then
			continue
		fi
		git -C "$barb" checkout -q -- "$file"
	done <"$record"
fi
printf '%s\n' "${files[@]}" >"$record"
