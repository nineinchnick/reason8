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
if [ $# = 0 ]; then
	echo "stage_patches.sh: no patches given for $barb" >&2
	exit 1
fi
# a file a patch creates or deletes has no version of BARb's to start from or go back to
if grep -lE '^(\+\+\+|---) /dev/null' "$@" >&2; then
	echo "stage_patches.sh: these patches create or delete a file, which staging does not handle" >&2
	exit 1
fi
record=$barb/.reason8-patched
staging=$(mktemp -d "$(dirname "$barb")/reason8-patches.XXXXXX")
trap 'rm -rf "$staging"' EXIT

mapfile -t files < <(sed -n 's|^+++ b/||p' "$@" | cut -f1 | sort -u)
mapfile -t recorded < <(if [ -f "$record" ]; then cat "$record"; fi)
for file in "${files[@]}"; do
	mkdir -p "$staging/$(dirname "$file")"
	git -C "$barb" show "HEAD:$file" >"$staging/$file"
done
for patch_file in "$@"; do
	patch -s -d "$staging" -p1 --no-backup-if-mismatch <"$patch_file"
done
# the record names every file that may differ from BARb's before any is changed, so that a
# build stopped halfway still puts them all back next time
write_record() {
	printf '%s\n' "$@" | sort -u >"$record.new"
	mv "$record.new" "$record"
}
write_record "${recorded[@]}" "${files[@]}"
for file in "${files[@]}"; do
	if ! cmp -s "$staging/$file" "$barb/$file"; then
		cp "$staging/$file" "$barb/$file"
	fi
done
for file in "${recorded[@]}"; do
	if printf '%s\n' "${files[@]}" | grep -qxF -- "$file"; then
		continue
	fi
	git -C "$barb" checkout -q -- "$file"
done
write_record "${files[@]}"
