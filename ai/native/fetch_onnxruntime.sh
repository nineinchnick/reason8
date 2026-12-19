#!/usr/bin/env bash
# Fetch and SHA-256-verify the pinned ONNX Runtime C API headers and shared
# library for Linux x86-64 or Windows x86-64. Called by build.sh and test.sh.
#
#   ai/native/fetch_onnxruntime.sh <linux|windows> <dest dir>
set -euo pipefail

ort_version=1.32.0
linux_archive=onnxruntime-linux-x64-$ort_version.tgz
linux_sha256=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
windows_archive=onnxruntime-win-x64-$ort_version.zip
windows_sha256=aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127
release_url="https://github.com/microsoft/onnxruntime/releases/download/v$ort_version"

platform=${1:?platform: linux or windows}
dest=${2:?destination directory}

case $platform in
linux)
	archive=$linux_archive
	sha256=$linux_sha256
	runtime_lib=libonnxruntime.so.1
	archive_lib=lib/libonnxruntime.so.$ort_version
	;;
windows)
	archive=$windows_archive
	sha256=$windows_sha256
	runtime_lib=onnxruntime.dll
	archive_lib=lib/onnxruntime.dll
	;;
*)
	echo "unknown platform $platform: linux or windows" >&2
	exit 1
	;;
esac

headers=(onnxruntime_c_api.h onnxruntime_error_code.h onnxruntime_ep_c_api.h)
marker=$dest/.version

has_runtime() {
	local root=$1 library=$2 header
	nonempty_file "$root/$library" || return 1
	for header in "${headers[@]}"; do
		nonempty_file "$root/include/$header" || return 1
	done
}

nonempty_file() {
	[ -f "$1" ] && [ -s "$1" ]
}

install_runtime() {
	local root=$1 header
	rm -f "$marker"
	for header in "${headers[@]}"; do
		cp -T "$root/include/$header" "$dest/include/$header"
	done
	cp -T "$root/$archive_lib" "$dest/$runtime_lib"
	echo "$ort_version-$platform" >"$marker"
}

if has_runtime "$dest" "$runtime_lib" &&
	[ "$(cat "$marker" 2>/dev/null || true)" = "$ort_version-$platform" ]; then
	exit 0
fi

mkdir -p "$dest/include"
if [ -n "${ONNXRUNTIME_DIR:-}" ] && has_runtime "$ONNXRUNTIME_DIR" "$archive_lib"; then
	install_runtime "$ONNXRUNTIME_DIR"
	exit 0
fi

tmp=$(mktemp -d "${dest}/.download.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

curl -fsSL -o "$tmp/$archive" "$release_url/$archive"
echo "$sha256  $tmp/$archive" | sha256sum --check --quiet

if [ "$platform" = linux ]; then
	tar -xzf "$tmp/$archive" -C "$tmp"
	extracted=$tmp/onnxruntime-linux-x64-$ort_version
else
	if command -v unzip >/dev/null; then
		unzip -q "$tmp/$archive" -d "$tmp"
	else
		python3 -m zipfile -e "$tmp/$archive" "$tmp"
	fi
	extracted=$tmp/onnxruntime-win-x64-$ort_version
fi

install_runtime "$extracted"
