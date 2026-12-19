#!/usr/bin/env bash
# Exercise the Windows package layout without downloading a runtime or running it.
set -euo pipefail

fetch=$(dirname "$(realpath "$0")")/../fetch_onnxruntime.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export ONNXRUNTIME_DIR=$work/package
cache=$work/cache
mkdir -p "$ONNXRUNTIME_DIR"/{include,lib}
echo runtime >"$ONNXRUNTIME_DIR/lib/onnxruntime.dll"
for header in onnxruntime_c_api.h onnxruntime_ep_c_api.h onnxruntime_error_code.h; do
	echo "$header" >"$ONNXRUNTIME_DIR/include/$header"
done

"$fetch" windows "$cache"
for file in "$ONNXRUNTIME_DIR"/include/*.h; do
	rm "$cache/include/${file##*/}"
	"$fetch" windows "$cache"
	diff -r "$ONNXRUNTIME_DIR/include" "$cache/include"
done

header=$cache/include/onnxruntime_c_api.h
rm "$header"
mkdir "$header"
if "$fetch" windows "$cache" 2>"$work/error"; then
	echo "accepted a directory in place of $header" >&2
	exit 1
fi
grep -Fq "$header" "$work/error"
test ! -e "$cache/.version"
