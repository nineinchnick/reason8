#!/usr/bin/env bash
# Compile and run the tests of the parts of the library that need no engine:
# the command budget, the choice, the bot's own orders, the event file, the
# army's state and pings, the sharing of builders, and the neural policy and
# the army model against their test vectors (tests/models). build.sh runs it with the
# compiler of the library before every build, CI with the system's compiler.
#
#   ai/native/test.sh [--windows] <work dir> <json lib> <compiler> [option ...]
#
# <json lib> is the folder with BARb's jsoncpp (json/jsoncpp.cpp, json/json.h),
# src/lib of its sources. Everything after it is the compiler's command: its
# own options (a sanitizer's, say) come before the ones the tests are always
# compiled with. The programs are left in <work dir>.
#
# --windows is for a compiler that makes Windows programs (MinGW): they are
# linked statically, and run only where Windows programs run (WSL).
set -euo pipefail

windows=
if [ "${1:-}" = --windows ]; then
	windows=1
	shift
fi
work_dir=$(realpath "${1:?work dir}")
json_lib=$(realpath "${2:?json lib: src/lib of the sources of BARb}")
shift 2
compiler=("$@")
if [ ${#compiler[@]} = 0 ]; then
	echo "test.sh needs the compiler's command after the json lib" >&2
	exit 1
fi
here=$(dirname "$(realpath "$0")")
models=$(realpath "$here/../../tests/models")
options=(-std=c++20 -O2 -Wall -Wextra -Werror -I "$here")
suffix=
link_options=(-ldl)
ort_platform=linux
ort_lib=libonnxruntime.so.1
run=1
if [ -n "$windows" ]; then
	suffix=.exe
	link_options=(-static)
	ort_platform=windows
	ort_lib=onnxruntime.dll
	if [ ! -e /proc/sys/fs/binfmt_misc/WSLInterop ]; then
		run=
	fi
fi
mkdir -p "$work_dir"
cd "$work_dir"

ort_dir=$work_dir/onnxruntime
"$here/fetch_onnxruntime.sh" "$ort_platform" "$ort_dir"
cp "$ort_dir/$ort_lib" "$work_dir/$ort_lib"
options+=(-I "$ort_dir/include")

# Compile test $1 and run it, on the vectors files $2 (separated by spaces)
# unless that is empty. What follows is compiled and linked with it.
check() {
	local test=$1 vectors=() file
	read -ra vectors <<<"$2"
	shift 2
	"${compiler[@]}" "${options[@]}" "$here/$test.cpp" "$@" "${link_options[@]}" \
		-o "$test$suffix"
	if [ -z "$run" ]; then
		return
	fi
	if [ -n "$windows" ]; then
		for file in "${!vectors[@]}"; do
			vectors[file]=$(wslpath -w "${vectors[file]}")
		done
	fi
	"./$test$suffix" "${vectors[@]}"
}

check test_budget ""
check test_next_order ""
check test_own_orders ""
check test_events "" "$here/Events.cpp"

# jsoncpp is BARb's file, not ours: compiled without the warnings
"${compiler[@]}" -std=c++20 -O2 -I "$json_lib" -c "$json_lib/json/jsoncpp.cpp" -o jsoncpp.o
# Prebuilt libonnxruntime.so manages its own arena/threads and can crash LSan's
# stop-the-world leak scan at exit; keep ASan memory checks and UBSan active.
ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=0" \
	check test_policy "$models/policy_vectors.json $models/policy_attention_vectors.json" \
	"$here/OnnxPolicy.cpp" -I "$json_lib" jsoncpp.o
check test_army "$models/army_vectors.json" -I "$json_lib" jsoncpp.o
check test_army_state "" -I "$json_lib" jsoncpp.o
check test_team_pings "" -I "$json_lib" jsoncpp.o
check test_sharing ""

if [ -z "$run" ]; then
	echo "the tests' .exe built but not run: this system runs no Windows programs" >&2
fi
